"""
StyleGAN2-ADA Implementation for High-Quality Synthetic Image Generation

Based on the specification for photorealistic, diverse synthetic images with minimal artifacts.
"""

import argparse
import json
import os
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Tuple, List

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torch.cuda.amp import autocast, GradScaler

try:
    import torchvision.transforms as transforms
    TORCHVISION_AVAILABLE = True
except ImportError:
    TORCHVISION_AVAILABLE = False


def _require_torch():
    if torch is None:
        raise ImportError(
            "PyTorch is required for StyleGAN2-ADA. "
            "Install it via `pip install -e .[image]` or "
            "`pip install torch torchvision pillow`."
        )


# ============================================================================
# Dataset with Augmentation
# ============================================================================

class ImageFolderDataset(Dataset):
    """Dataset loader with optional augmentation support."""

    def __init__(self, root: str, image_size: int = 256, augment: bool = False):
        _require_torch()
        self.root = Path(root)
        self.image_size = image_size
        self.augment = augment
        self.files = [
            p
            for p in sorted(self.root.glob("**/*"))
            if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}
        ]

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        img = Image.open(self.files[idx]).convert("RGB")
        
        # Resize to target size
        img = img.resize((self.image_size, self.image_size), Image.LANCZOS)
        
        # Convert to tensor and normalize to [-1, 1]
        if TORCHVISION_AVAILABLE:
            transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
            ])
            tensor = transform(img)
        else:
            arr = np.array(img, dtype=np.float32) / 127.5 - 1.0
            tensor = torch.from_numpy(arr).permute(2, 0, 1)
        
        return tensor


# ============================================================================
# Adaptive Discriminator Augmentation (ADA)
# ============================================================================

class AdaptiveAugment:
    """Adaptive Discriminator Augmentation following StyleGAN2-ADA."""
    
    def __init__(self, target_prob: float = 0.6, interval: int = 4, image_size: int = 256):
        self.target_prob = target_prob
        self.interval = interval
        self.image_size = image_size
        self.current_prob = 0.0
        self.step = 0
        
    def update(self, real_scores: torch.Tensor, fake_scores: torch.Tensor):
        """Update augmentation probability based on discriminator statistics."""
        self.step += 1
        if self.step % self.interval != 0:
            return
        
        # Compute overfitting heuristic: sign(real) - sign(fake)
        real_sign = (real_scores > 0).float().mean()
        fake_sign = (fake_scores < 0).float().mean()
        heuristic = real_sign - fake_sign
        
        # Adjust probability
        if heuristic > self.target_prob:
            self.current_prob = min(1.0, self.current_prob + 0.01)
        else:
            self.current_prob = max(0.0, self.current_prob - 0.01)
    
    def apply(self, images: torch.Tensor) -> torch.Tensor:
        """Apply augmentations with current probability."""
        if random.random() > self.current_prob:
            return images
        
        # Augmentation pool: rotation, translation, scale, brightness, contrast, blur, noise
        batch_size = images.shape[0]
        augmented = images.clone()
        
        for i in range(batch_size):
            img = augmented[i]
            
            # Small rotation (±8-12°)
            if random.random() < 0.5:
                angle = random.uniform(-12, 12)
                img = F.affine(img.unsqueeze(0), angle=angle, translate=[0, 0], 
                              scale=1.0, shear=0).squeeze(0)
            
            # Translation (±8-12%)
            if random.random() < 0.5:
                tx = random.uniform(-0.12, 0.12) * self.image_size
                ty = random.uniform(-0.12, 0.12) * self.image_size
                img = F.affine(img.unsqueeze(0), angle=0, translate=[tx, ty], 
                              scale=1.0, shear=0).squeeze(0)
            
            # Scale (0.9-1.1)
            if random.random() < 0.5:
                scale = random.uniform(0.9, 1.1)
                img = F.affine(img.unsqueeze(0), angle=0, translate=[0, 0], 
                              scale=scale, shear=0).squeeze(0)
                # Crop/center to original size
                _, h, w = img.shape
                if h > self.image_size or w > self.image_size:
                    img = F.center_crop(img, (self.image_size, self.image_size))
            
            # Brightness/Contrast jitter (±10-15%)
            if random.random() < 0.5:
                brightness = random.uniform(0.85, 1.15)
                img = img * brightness
                img = torch.clamp(img, -1, 1)
            
            if random.random() < 0.5:
                contrast = random.uniform(0.85, 1.15)
                mean = img.mean()
                img = (img - mean) * contrast + mean
                img = torch.clamp(img, -1, 1)
            
            # Gaussian blur
            if random.random() < 0.3:
                kernel_size = 3
                sigma = random.uniform(0.1, 1.0)
                img = self._gaussian_blur(img.unsqueeze(0), kernel_size, sigma).squeeze(0)
            
            # Additive Gaussian noise
            if random.random() < 0.3:
                noise = torch.randn_like(img) * 0.05
                img = img + noise
                img = torch.clamp(img, -1, 1)
            
            augmented[i] = img
        
        return augmented
    
    def _gaussian_blur(self, img: torch.Tensor, kernel_size: int, sigma: float) -> torch.Tensor:
        """Apply Gaussian blur."""
        channels = img.shape[1]
        kernel = self._gaussian_kernel(kernel_size, sigma).to(img.device)
        kernel = kernel.view(1, 1, kernel_size, kernel_size).repeat(channels, 1, 1, 1)
        padding = kernel_size // 2
        return F.conv2d(img, kernel, padding=padding, groups=channels)
    
    def _gaussian_kernel(self, size: int, sigma: float) -> torch.Tensor:
        """Generate Gaussian kernel."""
        coords = torch.arange(size, dtype=torch.float32)
        coords -= size // 2
        g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
        g /= g.sum()
        kernel = g[:, None] * g[None, :]
        return kernel


# ============================================================================
# StyleGAN2-ADA Generator
# ============================================================================

class MappingNetwork(nn.Module):
    """8-layer MLP mapping network."""
    
    def __init__(self, z_dim: int = 512, w_dim: int = 512, num_layers: int = 8):
        super().__init__()
        layers = []
        for i in range(num_layers):
            layers.extend([
                nn.Linear(z_dim if i == 0 else w_dim, w_dim),
                nn.LeakyReLU(0.2, inplace=True)
            ])
        self.net = nn.Sequential(*layers)
    
    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class StyleModulation(nn.Module):
    """Style modulation with demodulation (StyleGAN2)."""
    
    def __init__(self, in_channels: int, out_channels: int, w_dim: int):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.w_dim = w_dim
        
        self.style = nn.Linear(w_dim, in_channels)
        self.weight = nn.Parameter(torch.randn(out_channels, in_channels, 1, 1))
        self.bias = nn.Parameter(torch.zeros(out_channels))
    
    def forward(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        batch_size = x.shape[0]
        
        # Ensure w is a tensor and has correct shape
        if not isinstance(w, torch.Tensor):
            raise TypeError(f"w must be a Tensor, got {type(w)}")
        if w.dim() == 1:
            w = w.unsqueeze(0).repeat(batch_size, 1)
        elif w.dim() == 2 and w.shape[0] != batch_size:
            w = w[:batch_size]
        
        # Style modulation
        style = self.style(w)  # [B, in_channels]
        style = style.view(batch_size, 1, self.in_channels, 1, 1)
        
        # Weight modulation
        weight = self.weight.unsqueeze(0)  # [1, out, in, 1, 1]
        weight = weight * (style + 1)  # [B, out, in, 1, 1]
        
        # Demodulation
        d = torch.rsqrt(weight.pow(2).sum([2, 3, 4], keepdim=True) + 1e-8)
        weight = weight * d
        
        # Reshape for conv
        weight = weight.view(batch_size * self.out_channels, self.in_channels, 1, 1)
        x = x.view(1, batch_size * self.in_channels, *x.shape[2:])
        
        # Apply modulated conv
        x = F.conv2d(x, weight, bias=None, stride=1, padding=0, groups=batch_size)
        x = x.view(batch_size, self.out_channels, *x.shape[2:])
        
        # Add bias and noise
        x = x + self.bias.view(1, -1, 1, 1)
        
        return x


class GeneratorBlock(nn.Module):
    """Generator block with style modulation."""
    
    def __init__(self, in_channels: int, out_channels: int, w_dim: int, 
                 resolution: int, use_noise: bool = True):
        super().__init__()
        self.resolution = resolution
        self.use_noise = use_noise
        
        self.style1 = StyleModulation(in_channels, out_channels, w_dim)
        self.style2 = StyleModulation(out_channels, out_channels, w_dim)
        
        if use_noise:
            # Noise will be added after upsampling, so use target resolution
            target_res = resolution * 2 if resolution < 512 else resolution
            self.noise1 = nn.Parameter(torch.zeros(1, 1, target_res, target_res))
            self.noise2 = nn.Parameter(torch.zeros(1, 1, target_res, target_res))
        
        self.upsample = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.activation = nn.LeakyReLU(0.2, inplace=True)
    
    def forward(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        # Upsample
        x = self.upsample(x)
        _, _, h, width = x.shape
        
        # First style conv
        x = self.style1(x, w)
        if self.use_noise:
            # Resize noise to match current spatial size
            noise1 = F.interpolate(self.noise1, size=(h, width), mode='bilinear', align_corners=False)
            x = x + noise1
        x = self.activation(x)
        
        # Second style conv
        x = self.style2(x, w)
        if self.use_noise:
            noise2 = F.interpolate(self.noise2, size=(h, width), mode='bilinear', align_corners=False)
            x = x + noise2
        x = self.activation(x)
        
        return x


class Generator(nn.Module):
    """StyleGAN2-ADA Generator."""
    
    def __init__(self, z_dim: int = 512, w_dim: int = 512, 
                 image_size: int = 256, fmap_base: int = 8192, fmap_max: int = 512,
                 num_channels: int = 3):
        super().__init__()
        self.z_dim = z_dim
        self.w_dim = w_dim
        self.image_size = image_size
        self.num_channels = num_channels
        
        # Mapping network
        self.mapping = MappingNetwork(z_dim, w_dim, num_layers=8)
        
        # Compute number of blocks needed
        log2_resolution = int(np.log2(image_size))
        self.num_blocks = log2_resolution - 1  # 4x4 -> target resolution
        
        # Initial constant
        self.const = nn.Parameter(torch.randn(1, fmap_max, 4, 4))
        
        # Generator blocks
        self.blocks = nn.ModuleList()
        in_channels = fmap_max
        
        for i in range(self.num_blocks):
            resolution = 4 * (2 ** i)
            out_channels = min(fmap_base // (2 ** (i + 1)), fmap_max)
            self.blocks.append(
                GeneratorBlock(in_channels, out_channels, w_dim, resolution)
            )
            in_channels = out_channels
        
        # To RGB
        self.to_rgb = nn.Conv2d(in_channels, num_channels, 1)
        self.tanh = nn.Tanh()
    
    def forward(self, z: torch.Tensor, truncation_psi: float = 1.0, 
                w_avg: Optional[torch.Tensor] = None) -> torch.Tensor:
        batch_size = z.shape[0]
        
        # Map to w-space
        w = self.mapping(z)
        
        # Truncation trick
        if truncation_psi < 1.0 and w_avg is not None:
            w = w_avg + truncation_psi * (w - w_avg)
        
        # Broadcast w for each block
        w = w.unsqueeze(1).repeat(1, self.num_blocks + 1, 1)
        
        # Start from constant
        x = self.const.repeat(batch_size, 1, 1, 1)
        
        # Apply blocks
        for i, block in enumerate(self.blocks):
            # Extract w for this block: [B, w_dim]
            w_i = w[:, i].clone() if w.dim() == 3 else w
            x = block(x, w_i)
        
        # To RGB
        x = self.to_rgb(x)
        x = self.tanh(x)
        
        return x


# ============================================================================
# StyleGAN2-ADA Discriminator
# ============================================================================

class DiscriminatorBlock(nn.Module):
    """Discriminator block with downsampling."""
    
    def __init__(self, in_channels: int, out_channels: int, resolution: int):
        super().__init__()
        self.resolution = resolution
        
        # Main path
        self.conv1 = nn.Conv2d(in_channels, in_channels, 3, padding=1)
        self.conv2 = nn.Conv2d(in_channels, out_channels, 3, padding=1, stride=2)
        self.activation = nn.LeakyReLU(0.2, inplace=True)
        
        # Residual connection (downsample and change channels)
        if in_channels != out_channels:
            self.residual = nn.Conv2d(in_channels, out_channels, 1, stride=2)
        else:
            self.residual = nn.Conv2d(in_channels, out_channels, 1, stride=2)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Residual path
        residual = self.residual(x)
        
        # Main path
        x = self.activation(self.conv1(x))
        x = self.activation(self.conv2(x))
        
        return x + residual


class Discriminator(nn.Module):
    """StyleGAN2-ADA Discriminator."""
    
    def __init__(self, image_size: int = 256, fmap_base: int = 8192, 
                 fmap_max: int = 512, num_channels: int = 3):
        super().__init__()
        self.image_size = image_size
        
        # Compute number of blocks
        log2_resolution = int(np.log2(image_size))
        self.num_blocks = log2_resolution - 1
        
        # Initial from RGB
        self.from_rgb = nn.Conv2d(num_channels, fmap_max, 1)
        
        # Discriminator blocks
        self.blocks = nn.ModuleList()
        in_channels = fmap_max
        
        for i in range(self.num_blocks - 1, -1, -1):
            resolution = 4 * (2 ** i)
            out_channels = min(fmap_base // (2 ** i), fmap_max)
            if i == 0:
                out_channels = fmap_max
            self.blocks.append(
                DiscriminatorBlock(in_channels, out_channels, resolution)
            )
            in_channels = out_channels
        
        # Minibatch stddev
        self.minibatch_stddev = MinibatchStddev()
        
        # Final layers
        self.final_conv = nn.Conv2d(in_channels + 1, fmap_max, 3, padding=1)
        # Use adaptive pooling to ensure consistent size
        self.adaptive_pool = nn.AdaptiveAvgPool2d((4, 4))
        self.final_linear = nn.Linear(fmap_max * 4 * 4, 1)
        self.activation = nn.LeakyReLU(0.2, inplace=True)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # From RGB
        x = self.from_rgb(x)
        x = self.activation(x)
        
        # Apply blocks
        for block in self.blocks:
            x = block(x)
        
        # Minibatch stddev
        x = self.minibatch_stddev(x)
        
        # Final layers
        x = self.activation(self.final_conv(x))
        # Adaptive pool to ensure 4x4 size
        x = self.adaptive_pool(x)
        # Flatten: [B, C, 4, 4] -> [B, C*16]
        x = x.view(x.shape[0], -1)
        x = self.final_linear(x)
        
        return x


class MinibatchStddev(nn.Module):
    """Minibatch standard deviation layer."""
    
    def __init__(self, group_size: int = 4, num_channels: int = 1):
        super().__init__()
        self.group_size = group_size
        self.num_channels = num_channels
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, channels, height, width = x.shape
        group_size = min(self.group_size, batch_size)
        
        if batch_size < group_size:
            # If batch is smaller than group size, just add zeros
            y = torch.zeros(batch_size, 1, height, width, device=x.device, dtype=x.dtype)
            return torch.cat([x, y], dim=1)
        
        # Reshape to groups
        # Calculate how many groups we can make
        num_groups = batch_size // group_size
        remainder = batch_size % group_size
        
        if remainder > 0:
            # Process full groups first
            x_groups = x[:num_groups * group_size].view(num_groups, group_size, channels, height, width)
            # Compute stddev for each group
            y_groups = x_groups - x_groups.mean(dim=1, keepdim=True)
            y_groups = y_groups.pow(2).mean(dim=1, keepdim=True)
            y_groups = (y_groups + 1e-8).sqrt()
            # Average over spatial dimensions
            y_groups = y_groups.mean(dim=[3, 4], keepdim=True)  # [num_groups, 1, channels, 1, 1]
            y_groups = y_groups.squeeze(1).squeeze(-1).squeeze(-1)  # [num_groups, channels]
            y_groups = y_groups.mean(dim=1, keepdim=True)  # [num_groups, 1]
            y_groups = y_groups.unsqueeze(-1).unsqueeze(-1)  # [num_groups, 1, 1, 1]
            y_groups = y_groups.repeat(1, 1, height, width)  # [num_groups, 1, height, width]
            y_groups = y_groups.repeat_interleave(group_size, dim=0)  # [num_groups*group_size, 1, height, width]
            
            # Handle remainder
            y_remainder = torch.zeros(remainder, 1, height, width, device=x.device, dtype=x.dtype)
            y = torch.cat([y_groups, y_remainder], dim=0)
        else:
            # All batches fit into groups
            x_groups = x.view(num_groups, group_size, channels, height, width)
            y_groups = x_groups - x_groups.mean(dim=1, keepdim=True)
            y_groups = y_groups.pow(2).mean(dim=1, keepdim=True)
            y_groups = (y_groups + 1e-8).sqrt()
            y_groups = y_groups.mean(dim=[3, 4], keepdim=True)
            y_groups = y_groups.squeeze(1).squeeze(-1).squeeze(-1)
            y_groups = y_groups.mean(dim=1, keepdim=True)
            y_groups = y_groups.unsqueeze(-1).unsqueeze(-1)
            y_groups = y_groups.repeat(1, 1, height, width)
            y = y_groups.repeat_interleave(group_size, dim=0)
        
        # Concatenate
        return torch.cat([x, y], dim=1)


# ============================================================================
# Loss Functions and Regularizers
# ============================================================================

def non_saturating_loss(real_scores: torch.Tensor, fake_scores: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Non-saturating logistic loss."""
    loss_real = F.softplus(-real_scores).mean()
    loss_fake = F.softplus(fake_scores).mean()
    loss_d = loss_real + loss_fake
    loss_g = F.softplus(-fake_scores).mean()
    return loss_d, loss_g


def r1_penalty(real_images: torch.Tensor, real_scores: torch.Tensor) -> torch.Tensor:
    """R1 gradient penalty on real images."""
    grad = torch.autograd.grad(
        outputs=real_scores.sum(),
        inputs=real_images,
        create_graph=True,
        retain_graph=True
    )[0]
    penalty = grad.pow(2).sum([1, 2, 3]).mean()
    return penalty


def path_length_penalty(fake_images: torch.Tensor, latents: torch.Tensor, 
                       pl_weight: float = 2.0) -> torch.Tensor:
    """Path length regularization."""
    noise = torch.randn_like(fake_images) / np.sqrt(np.prod(fake_images.shape[2:]))
    grad = torch.autograd.grad(
        outputs=(fake_images * noise).sum(),
        inputs=latents,
        create_graph=True,
        retain_graph=True
    )[0]
    pl_penalty = (grad.pow(2).sum(1).mean() - pl_weight).pow(2)
    return pl_penalty


# ============================================================================
# EMA (Exponential Moving Average)
# ============================================================================

class EMA:
    """Exponential Moving Average for generator weights."""
    
    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.model = model
        self.decay = decay
        self.shadow = {}
        self.backup = {}
        
        # Initialize shadow weights
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()
    
    def update(self):
        """Update EMA weights."""
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                assert name in self.shadow
                new_average = (1.0 - self.decay) * param.data + self.decay * self.shadow[name]
                self.shadow[name] = new_average.clone()
    
    def apply_shadow(self):
        """Apply shadow weights to model."""
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                assert name in self.shadow
                self.backup[name] = param.data
                param.data = self.shadow[name]
    
    def restore(self):
        """Restore original weights."""
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                assert name in self.backup
                param.data = self.backup[name]
        self.backup = {}


# ============================================================================
# Configuration
# ============================================================================

@dataclass
class StyleGAN2Config:
    """StyleGAN2-ADA training configuration."""
    # Data
    data_dir: str = "data/images/real"
    output_dir: str = "models/stylegan2_ada"
    image_size: int = 256
    num_channels: int = 3
    
    # Model
    z_dim: int = 512
    w_dim: int = 512
    mapping_layers: int = 8
    fmap_base: int = 8192
    fmap_max: int = 512
    
    # Training
    batch_size: int = 16
    lr_g: float = 0.002
    lr_d: float = 0.002
    betas: Tuple[float, float] = (0.0, 0.99)
    total_kimg: int = 25000  # 25k images (not epochs)
    snapshot_freq_kimg: int = 2000
    
    # Regularization
    r1_gamma: float = 10.0
    r1_interval: int = 16  # Apply R1 every N steps
    pl_weight: float = 2.0
    pl_interval: int = 16  # Apply PL every N steps
    
    # ADA
    ada_target: float = 0.6
    ada_interval: int = 4
    
    # EMA
    ema_decay: float = 0.999
    
    # Sampling
    truncation_psi: float = 0.7
    
    # Misc
    seed: int = 42
    use_mixed_precision: bool = True
    device: Optional[str] = None
    
    def __post_init__(self):
        if isinstance(self.betas, (list, tuple)) and len(self.betas) == 2:
            self.betas = tuple(self.betas)


# ============================================================================
# Training Function
# ============================================================================

def train_stylegan2_ada(config: StyleGAN2Config):
    """Train StyleGAN2-ADA model."""
    _require_torch()
    
    # Set random seeds
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    random.seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)
    
    # Device
    device = config.device or ("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(device)
    print(f"Using device: {device}")
    
    # Dataset
    dataset = ImageFolderDataset(config.data_dir, config.image_size, augment=False)
    if len(dataset) == 0:
        raise ValueError(f"No images found in {config.data_dir}.")
    
    loader = DataLoader(dataset, batch_size=config.batch_size, shuffle=True, 
                       num_workers=2, pin_memory=True if device.type == 'cuda' else False)
    
    # Models
    generator = Generator(
        z_dim=config.z_dim, w_dim=config.w_dim, image_size=config.image_size,
        fmap_base=config.fmap_base, fmap_max=config.fmap_max,
        num_channels=config.num_channels
    ).to(device)
    
    discriminator = Discriminator(
        image_size=config.image_size, fmap_base=config.fmap_base,
        fmap_max=config.fmap_max, num_channels=config.num_channels
    ).to(device)
    
    # EMA
    ema = EMA(generator, decay=config.ema_decay)
    
    # Optimizers
    opt_g = torch.optim.Adam(generator.parameters(), lr=config.lr_g, 
                             betas=config.betas, eps=1e-8)
    opt_d = torch.optim.Adam(discriminator.parameters(), lr=config.lr_d,
                             betas=config.betas, eps=1e-8)
    
    # Mixed precision
    scaler_g = GradScaler() if config.use_mixed_precision else None
    scaler_d = GradScaler() if config.use_mixed_precision else None
    
    # ADA
    ada = AdaptiveAugment(target_prob=config.ada_target, interval=config.ada_interval,
                         image_size=config.image_size)
    
    # Training state
    step = 0
    kimg = 0
    total_steps = config.total_kimg * 1000 // config.batch_size
    
    # Output directory
    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # History
    history = []
    
    print(f"Starting training: {total_steps} steps ({config.total_kimg} kimg)")
    print(f"Generator parameters: {sum(p.numel() for p in generator.parameters()):,}")
    print(f"Discriminator parameters: {sum(p.numel() for p in discriminator.parameters()):,}")
    
    generator.train()
    discriminator.train()
    
    while step < total_steps:
        for real_images in loader:
            if step >= total_steps:
                break
            
            real_images = real_images.to(device)
            batch_size = real_images.shape[0]
            
            # Sample latents
            z = torch.randn(batch_size, config.z_dim, device=device)
            
            # ========== Train Discriminator ==========
            discriminator.zero_grad()
            
            # Real images with ADA
            real_images_aug = ada.apply(real_images)
            real_scores = discriminator(real_images_aug)
            
            # Fake images
            with torch.no_grad():
                fake_images = generator(z, truncation_psi=1.0)
            fake_images_aug = ada.apply(fake_images)
            fake_scores = discriminator(fake_images_aug.detach())
            
            # Loss
            loss_d, _ = non_saturating_loss(real_scores, fake_scores)
            
            # R1 regularization (lazy)
            if step % config.r1_interval == 0:
                real_images.requires_grad_(True)
                real_scores_r1 = discriminator(real_images)
                r1_pen = r1_penalty(real_images, real_scores_r1)
                loss_d = loss_d + config.r1_gamma * r1_pen
            
            # Backward
            if config.use_mixed_precision:
                scaler_d.scale(loss_d).backward()
                scaler_d.step(opt_d)
                scaler_d.update()
            else:
                loss_d.backward()
                opt_d.step()
            
            # ========== Train Generator ==========
            generator.zero_grad()
            
            # Generate fake images
            fake_images = generator(z, truncation_psi=1.0)
            fake_images_aug = ada.apply(fake_images)
            fake_scores = discriminator(fake_images_aug)
            
            # Loss
            _, loss_g = non_saturating_loss(real_scores.detach(), fake_scores)
            
            # Path length regularization (lazy)
            if step % config.pl_interval == 0:
                pl_pen = path_length_penalty(fake_images, z, config.pl_weight)
                loss_g = loss_g + pl_pen
            
            # Backward
            if config.use_mixed_precision:
                scaler_g.scale(loss_g).backward()
                scaler_g.step(opt_g)
                scaler_g.update()
            else:
                loss_g.backward()
                opt_g.step()
            
            # Update EMA
            ema.update()
            
            # Update ADA
            ada.update(real_scores.detach(), fake_scores.detach())
            
            # Logging
            step += 1
            kimg = (step * config.batch_size) / 1000
            
            if step % 100 == 0:
                history.append({
                    "step": step,
                    "kimg": kimg,
                    "loss_d": loss_d.item(),
                    "loss_g": loss_g.item(),
                    "ada_prob": ada.current_prob,
                    "real_score": real_scores.mean().item(),
                    "fake_score": fake_scores.mean().item()
                })
                print(f"Step {step}/{total_steps} ({kimg:.1f} kimg) | "
                      f"Loss D: {loss_d.item():.4f} | Loss G: {loss_g.item():.4f} | "
                      f"ADA p: {ada.current_prob:.3f}")
            
            # Snapshot
            snapshot_interval = max(1, config.snapshot_freq_kimg * 1000 // config.batch_size)
            if step % snapshot_interval == 0:
                save_checkpoint(generator, discriminator, ema, opt_g, opt_d, 
                              step, kimg, out_dir, config)
                generate_samples(generator, ema, out_dir, config, step, num_samples=16)
    
    # Final save
    save_checkpoint(generator, discriminator, ema, opt_g, opt_d, 
                   step, kimg, out_dir, config)
    
    # Save history
    history_path = out_dir / "training_history.json"
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)
    
    print(f"Training complete! Final checkpoint saved to {out_dir}")
    return {"model_path": str(out_dir / "generator_ema.pt"), "history_path": str(history_path)}


def save_checkpoint(generator, discriminator, ema, opt_g, opt_d, step, kimg, out_dir, config):
    """Save training checkpoint."""
    checkpoint = {
        "generator_state_dict": generator.state_dict(),
        "discriminator_state_dict": discriminator.state_dict(),
        "generator_ema_state_dict": {k: v for k, v in ema.shadow.items()},
        "opt_g_state_dict": opt_g.state_dict(),
        "opt_d_state_dict": opt_d.state_dict(),
        "step": step,
        "kimg": kimg,
        "config": config.__dict__,
    }
    
    # Save regular checkpoint
    torch.save(checkpoint, out_dir / "checkpoint.pt")
    
    # Save EMA generator separately
    ema.apply_shadow()
    torch.save(generator.state_dict(), out_dir / "generator_ema.pt")
    ema.restore()
    
    print(f"Checkpoint saved at step {step} ({kimg:.1f} kimg)")


def generate_samples(generator, ema, out_dir, config, step: int, 
                    num_samples: int = 16, truncation_psi: Optional[float] = None):
    """Generate sample images."""
    device = next(generator.parameters()).device
    truncation_psi = truncation_psi or config.truncation_psi
    
    # Use EMA for generation
    ema.apply_shadow()
    generator.eval()
    
    with torch.no_grad():
        z = torch.randn(num_samples, config.z_dim, device=device)
        images = generator(z, truncation_psi=truncation_psi)
        images = (images + 1) / 2  # [-1, 1] -> [0, 1]
        images = torch.clamp(images, 0, 1)
    
    generator.train()
    ema.restore()
    
    # Save grid
    sample_dir = out_dir / "samples"
    sample_dir.mkdir(exist_ok=True)
    _save_image_grid(images, sample_dir / f"step_{step:06d}.png")


def _save_image_grid(images: torch.Tensor, path: Path, nrow: int = 4):
    """Save image grid."""
    images = images.cpu()
    batch_size, channels, height, width = images.shape
    
    grid = Image.new("RGB", (nrow * width, (batch_size // nrow) * height))
    
    for idx, img in enumerate(images):
        img_np = (img.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        pil_img = Image.fromarray(img_np)
        
        x = (idx % nrow) * width
        y = (idx // nrow) * height
        grid.paste(pil_img, (x, y))
    
    grid.save(path)


def generate_images_stylegan2(model_path: str, out_dir: str, num_images: int = 16,
                             truncation_psi: float = 0.7, seed: Optional[int] = None,
                             device: Optional[str] = None):
    """Generate images from trained StyleGAN2-ADA model."""
    _require_torch()
    
    if seed is not None:
        torch.manual_seed(seed)
        np.random.seed(seed)
    
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(device)
    
    # Load checkpoint
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    config_dict = checkpoint.get("config", {})
    
    # Recreate config
    config = StyleGAN2Config(**config_dict)
    
    # Create generator
    generator = Generator(
        z_dim=config.z_dim, w_dim=config.w_dim, image_size=config.image_size,
        fmap_base=config.fmap_base, fmap_max=config.fmap_max,
        num_channels=config.num_channels
    ).to(device)
    
    # Load EMA weights
    if "generator_ema_state_dict" in checkpoint:
        generator.load_state_dict(checkpoint["generator_ema_state_dict"])
    else:
        generator.load_state_dict(checkpoint["generator_state_dict"])
    
    generator.eval()
    
    # Generate
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    
    with torch.no_grad():
        z = torch.randn(num_images, config.z_dim, device=device)
        images = generator(z, truncation_psi=truncation_psi)
        images = (images + 1) / 2
        images = torch.clamp(images, 0, 1)
    
    # Save individual images
    for idx, img in enumerate(images):
        img_np = (img.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
        pil_img = Image.fromarray(img_np)
        pil_img.save(out_path / f"synthetic_{idx:04d}.png")
    
    print(f"Generated {num_images} images to {out_path.resolve()}")


# ============================================================================
# CLI
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description="StyleGAN2-ADA Training and Generation")
    subparsers = parser.add_subparsers(dest="command", required=True)
    
    # Train command
    train_parser = subparsers.add_parser("train", help="Train StyleGAN2-ADA")
    train_parser.add_argument("--data", type=str, default="data/images/real")
    train_parser.add_argument("--out", type=str, default="models/stylegan2_ada")
    train_parser.add_argument("--image-size", type=int, default=256)
    train_parser.add_argument("--batch-size", type=int, default=16)
    train_parser.add_argument("--total-kimg", type=int, default=25000)
    train_parser.add_argument("--fmap-base", type=int, default=2048, help="Feature map base (reduce for smaller model)")
    train_parser.add_argument("--fmap-max", type=int, default=256, help="Feature map max (reduce for smaller model)")
    train_parser.add_argument("--lr-g", type=float, default=0.002)
    train_parser.add_argument("--lr-d", type=float, default=0.002)
    train_parser.add_argument("--r1-gamma", type=float, default=10.0)
    train_parser.add_argument("--pl-weight", type=float, default=2.0)
    train_parser.add_argument("--ada-target", type=float, default=0.6)
    train_parser.add_argument("--ema-decay", type=float, default=0.999)
    train_parser.add_argument("--seed", type=int, default=42)
    train_parser.add_argument("--mixed-precision", action="store_true", default=True)
    
    # Generate command
    gen_parser = subparsers.add_parser("generate", help="Generate images")
    gen_parser.add_argument("--model", type=str, required=True)
    gen_parser.add_argument("--out", type=str, default="data/images/synthetic")
    gen_parser.add_argument("--n", type=int, default=16)
    gen_parser.add_argument("--truncation-psi", type=float, default=0.7)
    gen_parser.add_argument("--seed", type=int, default=None)
    
    args = parser.parse_args()
    
    if args.command == "train":
        config = StyleGAN2Config(
            data_dir=args.data,
            output_dir=args.out,
            image_size=args.image_size,
            batch_size=args.batch_size,
            total_kimg=args.total_kimg,
            lr_g=args.lr_g,
            lr_d=args.lr_d,
            r1_gamma=args.r1_gamma,
            pl_weight=args.pl_weight,
            ada_target=args.ada_target,
            ema_decay=args.ema_decay,
            seed=args.seed,
            use_mixed_precision=args.mixed_precision,
            fmap_base=args.fmap_base,
            fmap_max=args.fmap_max
        )
        train_stylegan2_ada(config)
    else:
        generate_images_stylegan2(
            model_path=args.model,
            out_dir=args.out,
            num_images=args.n,
            truncation_psi=args.truncation_psi,
            seed=args.seed
        )


if __name__ == "__main__":
    main()

