import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

try:
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, Dataset
except ImportError:  # pragma: no cover - torch is optional
    torch = None
    nn = None
    DataLoader = None
    Dataset = object


def _require_torch():
    if torch is None:
        raise ImportError(
            "PyTorch is required for image GAN features. "
            "Install it via `pip install -e .[image]` or "
            "`pip install torch torchvision pillow`."
        )


class ImageFolderDataset(Dataset):
    """Minimal dataset loader without relying on torchvision."""

    def __init__(self, root: str, image_size: int = 64, convert_to_grayscale: bool = True):
        _require_torch()
        self.root = Path(root)
        self.image_size = image_size
        self.convert_to_grayscale = convert_to_grayscale
        self.files = [
            p
            for p in sorted(self.root.glob("**/*"))
            if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}
        ]

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        img = Image.open(self.files[idx])
        if self.convert_to_grayscale:
            img = img.convert("L")
        else:
            img = img.convert("RGB")
        img = img.resize((self.image_size, self.image_size), Image.LANCZOS)
        arr = np.array(img, dtype=np.float32) / 127.5 - 1.0  # [-1, 1]
        if len(arr.shape) == 2:
            tensor = torch.from_numpy(arr).unsqueeze(0)
        else:
            tensor = torch.from_numpy(arr).permute(2, 0, 1)
        return tensor


class Generator(nn.Module):
    def __init__(self, latent_dim: int = 128, feature_maps: int = 64, image_size: int = 64, num_channels: int = 1):
        super().__init__()
        self.image_size = image_size
        self.num_channels = num_channels
        
        # Calculate number of upsampling layers needed
        log2_size = int(np.log2(image_size))
        num_layers = log2_size - 2  # 4x4 -> image_size
        
        layers = []
        # Initial layer: latent -> feature_maps * 8
        layers.extend([
            nn.ConvTranspose2d(latent_dim, feature_maps * 8, 4, 1, 0, bias=False),
            nn.BatchNorm2d(feature_maps * 8),
            nn.ReLU(True)
        ])
        
        # Upsampling layers
        in_channels = feature_maps * 8
        for i in range(num_layers - 1):
            out_channels = max(feature_maps * (2 ** (num_layers - 2 - i)), feature_maps)
            layers.extend([
                nn.ConvTranspose2d(in_channels, out_channels, 4, 2, 1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(True)
            ])
            in_channels = out_channels
        
        # Final layer: to image
        layers.extend([
            nn.ConvTranspose2d(in_channels, num_channels, 4, 2, 1, bias=False),
            nn.Tanh()
        ])
        
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class Discriminator(nn.Module):
    def __init__(self, feature_maps: int = 64, image_size: int = 64, num_channels: int = 1):
        super().__init__()
        self.image_size = image_size
        
        # Calculate number of downsampling layers needed
        log2_size = int(np.log2(image_size))
        num_layers = log2_size - 2  # image_size -> 4x4
        
        layers = []
        # Initial layer: from image
        layers.extend([
            nn.Conv2d(num_channels, feature_maps, 4, 2, 1, bias=False),
            nn.LeakyReLU(0.2, inplace=True)
        ])
        
        # Downsampling layers
        in_channels = feature_maps
        for i in range(num_layers - 1):
            out_channels = min(feature_maps * (2 ** (i + 1)), feature_maps * 8)
            layers.extend([
                nn.Conv2d(in_channels, out_channels, 4, 2, 1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.LeakyReLU(0.2, inplace=True)
            ])
            in_channels = out_channels
        
        # Final layer: to single value
        layers.extend([
            nn.Conv2d(in_channels, 1, 4, 1, 0, bias=False),
            nn.Sigmoid()
        ])
        
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).view(-1, 1).squeeze(1)


def _weights_init(m):
    if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d, nn.BatchNorm2d)):
        nn.init.normal_(m.weight.data, 0.0, 0.02)


@dataclass
class TrainConfig:
    data_dir: str = "data/images/real"
    output_dir: str = "models"
    epochs: int = 10
    batch_size: int = 32
    latent_dim: int = 128
    lr: float = 2e-4
    beta1: float = 0.5
    image_size: int = 64
    device: Optional[str] = None


def train_gan(config: TrainConfig, resume_from_checkpoint: bool = True):
    _require_torch()

    dataset = ImageFolderDataset(config.data_dir, config.image_size, convert_to_grayscale=(config.image_size <= 128))
    if len(dataset) == 0:
        raise ValueError(f"No images found in {config.data_dir}.")

    # Determine number of channels from first image
    sample_img = dataset[0]
    num_channels = sample_img.shape[0]

    loader = DataLoader(dataset, batch_size=config.batch_size, shuffle=True, drop_last=True)

    device = config.device or ("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(device)

    out_dir = Path(config.output_dir)
    model_path = out_dir / "image_gan.pt"
    history_path = out_dir / "image_gan_history.json"
    
    start_epoch = 0
    history = []
    
    # Try to resume from checkpoint
    if resume_from_checkpoint and model_path.exists():
        print(f"Loading checkpoint from {model_path}...")
        checkpoint = torch.load(model_path, map_location=device, weights_only=False)
        config.latent_dim = checkpoint.get("latent_dim", config.latent_dim)
        config.image_size = checkpoint.get("image_size", config.image_size)
        num_channels = checkpoint.get("num_channels", num_channels)
        
        netG = Generator(config.latent_dim, image_size=config.image_size, num_channels=num_channels).to(device)
        netD = Discriminator(image_size=config.image_size, num_channels=num_channels).to(device)
        
        netG.load_state_dict(checkpoint["generator_state_dict"])
        if "discriminator_state_dict" in checkpoint:
            netD.load_state_dict(checkpoint["discriminator_state_dict"])
        
        if history_path.exists():
            with open(history_path, "r", encoding="utf-8") as fp:
                history = json.load(fp)
                if history:
                    start_epoch = history[-1]["epoch"]
                    print(f"Resuming from epoch {start_epoch}")
    else:
        netG = Generator(config.latent_dim, image_size=config.image_size, num_channels=num_channels).to(device)
        netD = Discriminator(image_size=config.image_size, num_channels=num_channels).to(device)
        netG.apply(_weights_init)
        netD.apply(_weights_init)

    criterion = nn.BCELoss()
    optimizerD = torch.optim.Adam(netD.parameters(), lr=config.lr, betas=(config.beta1, 0.999))
    optimizerG = torch.optim.Adam(netG.parameters(), lr=config.lr, betas=(config.beta1, 0.999))
    
    # Load optimizer states if available
    if resume_from_checkpoint and model_path.exists():
        checkpoint = torch.load(model_path, map_location=device)
        if "optimizerD_state_dict" in checkpoint:
            optimizerD.load_state_dict(checkpoint["optimizerD_state_dict"])
        if "optimizerG_state_dict" in checkpoint:
            optimizerG.load_state_dict(checkpoint["optimizerG_state_dict"])

    fixed_noise = torch.randn(16, config.latent_dim, 1, 1, device=device)

    for epoch in range(start_epoch, start_epoch + config.epochs):
        for real in loader:
            real = real.to(device)
            b_size = real.size(0)

            # Train Discriminator with label smoothing
            netD.zero_grad()
            # Label smoothing: use 0.9 instead of 1.0 for real labels
            label_real = torch.full((b_size,), 0.9, dtype=torch.float32, device=device)
            output_real = netD(real)
            loss_real = criterion(output_real, label_real)

            noise = torch.randn(b_size, config.latent_dim, 1, 1, device=device)
            fake = netG(noise)
            # Label smoothing: use 0.1 instead of 0.0 for fake labels
            label_fake = torch.full((b_size,), 0.1, dtype=torch.float32, device=device)
            output_fake = netD(fake.detach())
            loss_fake = criterion(output_fake, label_fake)

            lossD = loss_real + loss_fake
            lossD.backward()
            optimizerD.step()

            # Train Generator
            netG.zero_grad()
            label_gen = torch.full((b_size,), 1.0, dtype=torch.float32, device=device)
            output = netD(fake)
            lossG = criterion(output, label_gen)
            lossG.backward()
            optimizerG.step()

        current_epoch = epoch + 1
        history.append({"epoch": current_epoch, "lossD": lossD.item(), "lossG": lossG.item()})

        if current_epoch % max(1, (start_epoch + config.epochs) // 10) == 0 or current_epoch == (start_epoch + config.epochs):
            sample_dir = Path(config.output_dir) / "image_samples"
            sample_dir.mkdir(parents=True, exist_ok=True)
            with torch.no_grad():
                fake_samples = netG(fixed_noise).cpu()
            _save_grid(fake_samples, sample_dir / f"epoch_{current_epoch:04d}.png")
            print(
                f"[Epoch {current_epoch}/{start_epoch + config.epochs}] "
                f"lossD={lossD.item():.4f} lossG={lossG.item():.4f}"
            )
        
        # Save checkpoint periodically
        if current_epoch % 50 == 0 or current_epoch == (start_epoch + config.epochs):
            out_dir.mkdir(parents=True, exist_ok=True)
            checkpoint = {
                "generator_state_dict": netG.state_dict(),
                "discriminator_state_dict": netD.state_dict(),
                "optimizerD_state_dict": optimizerD.state_dict(),
                "optimizerG_state_dict": optimizerG.state_dict(),
                "latent_dim": config.latent_dim,
                "image_size": config.image_size,
                "num_channels": num_channels,
            }
            torch.save(checkpoint, model_path)
            
            with open(history_path, "w", encoding="utf-8") as fp:
                json.dump(history, fp, indent=2)

    # Final save
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "generator_state_dict": netG.state_dict(),
        "discriminator_state_dict": netD.state_dict(),
        "optimizerD_state_dict": optimizerD.state_dict(),
        "optimizerG_state_dict": optimizerG.state_dict(),
        "latent_dim": config.latent_dim,
        "image_size": config.image_size,
        "num_channels": num_channels,
    }
    torch.save(checkpoint, model_path)

    with open(history_path, "w", encoding="utf-8") as fp:
        json.dump(history, fp, indent=2)

    return {"model_path": str(model_path), "history_path": str(history_path)}


def _save_grid(tensor_batch: torch.Tensor, out_path: Path, nrow: int = 4):
    tensor_batch = (tensor_batch + 1) / 2  # back to [0,1]
    images = tensor_batch.clamp(0, 1).mul(255).byte().numpy()
    batch_size, channels, h, w = images.shape
    
    # Determine if grayscale or RGB
    if channels == 1:
        mode = "L"
        grid = Image.new("L", (nrow * w, (batch_size // nrow) * h))
        for idx, img in enumerate(images):
            pil_img = Image.fromarray(img.squeeze(0), mode="L")
            x = (idx % nrow) * w
            y = (idx // nrow) * h
            grid.paste(pil_img, (x, y))
    else:
        # RGB images
        mode = "RGB"
        grid = Image.new("RGB", (nrow * w, (batch_size // nrow) * h))
        for idx, img in enumerate(images):
            # Convert from [C, H, W] to [H, W, C] for PIL
            img_rgb = img.transpose(1, 2, 0)
            pil_img = Image.fromarray(img_rgb, mode="RGB")
            x = (idx % nrow) * w
            y = (idx // nrow) * h
            grid.paste(pil_img, (x, y))
    
    grid.save(out_path)


def generate_images(
    model_path: str,
    out_dir: str,
    num_images: int = 16,
    latent_dim: Optional[int] = None,
    image_size: Optional[int] = None,
    device: Optional[str] = None,
):
    _require_torch()
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    latent_dim = latent_dim or checkpoint["latent_dim"]
    image_size = image_size or checkpoint.get("image_size", 64)
    num_channels = checkpoint.get("num_channels", 1)
    gen = Generator(latent_dim, image_size=image_size, num_channels=num_channels)
    gen.load_state_dict(checkpoint["generator_state_dict"])

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(device)
    gen = gen.to(device)
    gen.eval()

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    with torch.no_grad():
        noise = torch.randn(num_images, latent_dim, 1, 1, device=device)
        samples = gen(noise).cpu()

    for idx, sample in enumerate(samples):
        img = (sample.permute(1, 2, 0).numpy() + 1) / 2
        img = (img * 255).clip(0, 255).astype(np.uint8)
        if num_channels == 1:
            img = img.squeeze(2) if img.shape[2] == 1 else img
            pil_img = Image.fromarray(img, mode="L")
        else:
            pil_img = Image.fromarray(img, mode="RGB")
        pil_img = pil_img.resize((image_size, image_size), Image.LANCZOS)
        pil_img.save(out_path / f"synthetic_{idx:04d}.png")

    print(f"Saved {num_images} synthetic images to {out_path.resolve()}")


def _build_parser():
    parser = argparse.ArgumentParser(description="Train or sample from a simple DCGAN.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="Train GAN on images")
    train_parser.add_argument("--data", type=str, default="data/images/real", help="Training image directory")
    train_parser.add_argument("--out", type=str, default="models", help="Output directory for checkpoints")
    train_parser.add_argument("--epochs", type=int, default=10)
    train_parser.add_argument("--batch-size", type=int, default=32)
    train_parser.add_argument("--latent-dim", type=int, default=128)
    train_parser.add_argument("--lr", type=float, default=2e-4)
    train_parser.add_argument("--image-size", type=int, default=64, help="Image size (64, 128, 256, etc.)")

    gen_parser = subparsers.add_parser("generate", help="Generate images from a trained GAN")
    gen_parser.add_argument("--model", type=str, default="models/image_gan.pt", help="Checkpoint path")
    gen_parser.add_argument("--out", type=str, default="data/images/synthetic", help="Output directory")
    gen_parser.add_argument("--n", type=int, default=16, help="Number of images to generate")
    gen_parser.add_argument("--latent-dim", type=int, default=None, help="Override latent dimension")

    return parser


def main():
    parser = _build_parser()
    args = parser.parse_args()

    if args.command == "train":
        config = TrainConfig(
            data_dir=args.data,
            output_dir=args.out,
            epochs=args.epochs,
            batch_size=args.batch_size,
            latent_dim=args.latent_dim,
            lr=args.lr,
            image_size=args.image_size,
        )
        train_gan(config)
    else:
        generate_images(
            model_path=args.model,
            out_dir=args.out,
            num_images=args.n,
            latent_dim=args.latent_dim,
        )


if __name__ == "__main__":
    main()
