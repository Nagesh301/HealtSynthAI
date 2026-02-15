"""
Evaluation metrics for synthetic image generation: FID, KID, LPIPS, and memorization checks.
"""

import numpy as np
from pathlib import Path
from typing import List, Tuple, Optional
import json

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset
    from PIL import Image
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

try:
    from scipy import linalg
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False

try:
    from sklearn.metrics import pairwise_distances
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False


def _require_torch():
    if not TORCH_AVAILABLE:
        raise ImportError("PyTorch is required for image evaluation.")


def _require_scipy():
    if not SCIPY_AVAILABLE:
        raise ImportError("SciPy is required for FID/KID computation.")


def _require_sklearn():
    if not SKLEARN_AVAILABLE:
        raise ImportError("scikit-learn is required for memorization checks.")


class InceptionV3Features:
    """Extract features using Inception V3 (for FID/KID)."""
    
    def __init__(self, device: Optional[str] = None):
        _require_torch()
        try:
            import torchvision.models as models
            self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
            self.model = models.inception_v3(pretrained=True, transform_input=False)
            self.model.fc = nn.Identity()  # Remove final classification layer
            self.model.eval()
            self.model.to(self.device)
        except ImportError:
            raise ImportError("torchvision is required for Inception V3 features")
    
    def __call__(self, images: torch.Tensor) -> np.ndarray:
        """Extract features from images."""
        with torch.no_grad():
            # Resize to 299x299 for Inception V3
            if images.shape[-1] != 299:
                images = F.interpolate(images, size=(299, 299), mode='bilinear', align_corners=False)
            
            # Normalize to [0, 1] if needed
            if images.min() < 0:
                images = (images + 1) / 2
            
            # Normalize for ImageNet
            mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(self.device)
            std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(self.device)
            images = (images - mean) / std
            
            features = self.model(images)
            return features.cpu().numpy()


def load_images_from_dir(directory: Path, image_size: int = 256, max_images: Optional[int] = None) -> torch.Tensor:
    """Load images from directory."""
    _require_torch()
    
    image_files = sorted([
        p for p in directory.glob("**/*")
        if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}
    ])
    
    if max_images:
        image_files = image_files[:max_images]
    
    images = []
    for img_path in image_files:
        try:
            img = Image.open(img_path).convert("RGB")
            img = img.resize((image_size, image_size), Image.LANCZOS)
            
            # Convert to tensor [0, 1]
            img_array = np.array(img, dtype=np.float32) / 255.0
            img_tensor = torch.from_numpy(img_array).permute(2, 0, 1)
            images.append(img_tensor)
        except Exception as e:
            print(f"Warning: Could not load {img_path}: {e}")
            continue
    
    if len(images) == 0:
        raise ValueError(f"No valid images found in {directory}")
    
    return torch.stack(images)


def compute_fid(real_features: np.ndarray, fake_features: np.ndarray) -> float:
    """Compute Fréchet Inception Distance (FID)."""
    _require_scipy()
    
    mu1, sigma1 = real_features.mean(axis=0), np.cov(real_features, rowvar=False)
    mu2, sigma2 = fake_features.mean(axis=0), np.cov(fake_features, rowvar=False)
    
    # Compute sum squared difference between means
    ssdiff = np.sum((mu1 - mu2) ** 2.0)
    
    # Compute sqrt of product between cov
    covmean = linalg.sqrtm(sigma1.dot(sigma2))
    
    # Check and correct imaginary numbers from sqrt
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    
    # Calculate FID
    fid = ssdiff + np.trace(sigma1 + sigma2 - 2.0 * covmean)
    
    return float(fid)


def compute_kid(real_features: np.ndarray, fake_features: np.ndarray, 
                subsample_size: int = 1000) -> Tuple[float, float]:
    """Compute Kernel Inception Distance (KID) with confidence interval."""
    _require_scipy()
    _require_sklearn()
    
    # Subsample if needed
    n_real = min(len(real_features), subsample_size)
    n_fake = min(len(fake_features), subsample_size)
    
    real_sub = real_features[np.random.choice(len(real_features), n_real, replace=False)]
    fake_sub = fake_features[np.random.choice(len(fake_features), n_fake, replace=False)]
    
    # Compute polynomial kernel (degree 3)
    def polynomial_kernel(X, Y):
        return (np.dot(X, Y.T) + 1) ** 3
    
    # Compute kernel matrices
    k_rr = polynomial_kernel(real_sub, real_sub)
    k_ff = polynomial_kernel(fake_sub, fake_sub)
    k_rf = polynomial_kernel(real_sub, fake_sub)
    
    # Compute KID
    kid = (k_rr.mean() + k_ff.mean() - 2 * k_rf.mean()) / (n_real * n_fake)
    
    # Simple confidence interval (std)
    std = np.std([k_rr.mean(), k_ff.mean(), -2 * k_rf.mean()])
    
    return float(kid), float(std)


def compute_lpips(real_images: torch.Tensor, fake_images: torch.Tensor) -> float:
    """Compute LPIPS (Learned Perceptual Image Patch Similarity)."""
    _require_torch()
    
    try:
        import lpips
        loss_fn = lpips.LPIPS(net='alex').to(real_images.device)
    except ImportError:
        print("Warning: lpips package not available. Install with: pip install lpips")
        return 0.0
    
    # Ensure images are in [0, 1] range
    if real_images.min() < 0:
        real_images = (real_images + 1) / 2
    if fake_images.min() < 0:
        fake_images = (fake_images + 1) / 2
    
    # Compute LPIPS
    with torch.no_grad():
        distances = []
        batch_size = 32
        for i in range(0, len(real_images), batch_size):
            real_batch = real_images[i:i+batch_size]
            fake_batch = fake_images[i:i+batch_size]
            dist = loss_fn(real_batch, fake_batch)
            distances.append(dist.cpu().numpy())
        
        lpips_score = np.mean(distances)
    
    return float(lpips_score)


def check_memorization(real_dir: Path, fake_dir: Path, 
                      feature_extractor, threshold: float = 0.95) -> dict:
    """Check for memorization using nearest neighbor search."""
    _require_torch()
    _require_sklearn()
    
    # Load images
    real_images = load_images_from_dir(real_dir)
    fake_images = load_images_from_dir(fake_dir)
    
    # Extract features
    print("Extracting features from real images...")
    real_features = []
    batch_size = 32
    for i in range(0, len(real_images), batch_size):
        batch = real_images[i:i+batch_size].to(feature_extractor.device)
        features = feature_extractor(batch)
        real_features.append(features)
    real_features = np.vstack(real_features)
    
    print("Extracting features from synthetic images...")
    fake_features = []
    for i in range(0, len(fake_images), batch_size):
        batch = fake_images[i:i+batch_size].to(feature_extractor.device)
        features = feature_extractor(batch)
        fake_features.append(features)
    fake_features = np.vstack(fake_features)
    
    # Compute nearest neighbors
    print("Computing nearest neighbors...")
    distances = pairwise_distances(fake_features, real_features, metric='euclidean')
    nearest_distances = distances.min(axis=1)
    nearest_indices = distances.argmin(axis=1)
    
    # Compute SSIM for nearest neighbors (simplified - using feature similarity)
    # Normalize features for cosine similarity
    from sklearn.preprocessing import normalize
    real_norm = normalize(real_features)
    fake_norm = normalize(fake_features)
    
    similarities = np.dot(fake_norm, real_norm.T)
    max_similarities = similarities.max(axis=1)
    
    # Count memorized samples
    memorized = (max_similarities > threshold).sum()
    memorization_rate = memorized / len(fake_images)
    
    results = {
        "total_synthetic": len(fake_images),
        "memorized_samples": int(memorized),
        "memorization_rate": float(memorization_rate),
        "mean_similarity": float(max_similarities.mean()),
        "max_similarity": float(max_similarities.max()),
        "threshold": threshold
    }
    
    return results


def evaluate_synthetic_images(real_dir: Path, fake_dir: Path, 
                             output_dir: Optional[Path] = None,
                             max_images: Optional[int] = None) -> dict:
    """Comprehensive evaluation of synthetic images."""
    _require_torch()
    _require_scipy()
    
    print("Loading images...")
    real_images = load_images_from_dir(real_dir, max_images=max_images)
    fake_images = load_images_from_dir(fake_dir, max_images=max_images)
    
    print(f"Loaded {len(real_images)} real and {len(fake_images)} synthetic images")
    
    # Extract features
    print("Extracting Inception V3 features...")
    feature_extractor = InceptionV3Features()
    
    real_features = []
    fake_features = []
    batch_size = 32
    
    for i in range(0, len(real_images), batch_size):
        batch = real_images[i:i+batch_size].to(feature_extractor.device)
        features = feature_extractor(batch)
        real_features.append(features)
    
    for i in range(0, len(fake_images), batch_size):
        batch = fake_images[i:i+batch_size].to(feature_extractor.device)
        features = feature_extractor(batch)
        fake_features.append(features)
    
    real_features = np.vstack(real_features)
    fake_features = np.vstack(fake_features)
    
    # Compute metrics
    print("Computing FID...")
    fid = compute_fid(real_features, fake_features)
    
    print("Computing KID...")
    kid, kid_std = compute_kid(real_features, fake_features)
    
    print("Computing LPIPS...")
    lpips_score = compute_lpips(real_images, fake_images)
    
    print("Checking memorization...")
    memorization = check_memorization(real_dir, fake_dir, feature_extractor)
    
    results = {
        "fid": fid,
        "kid": kid,
        "kid_std": kid_std,
        "lpips": lpips_score,
        "memorization": memorization,
        "num_real": len(real_images),
        "num_synthetic": len(fake_images)
    }
    
    # Save results
    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        with open(output_dir / "image_evaluation.json", "w") as f:
            json.dump(results, f, indent=2)
        print(f"Results saved to {output_dir / 'image_evaluation.json'}")
    
    return results


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Evaluate synthetic images")
    parser.add_argument("--real", type=str, required=True, help="Directory with real images")
    parser.add_argument("--synthetic", type=str, required=True, help="Directory with synthetic images")
    parser.add_argument("--out", type=str, default="reports", help="Output directory")
    parser.add_argument("--max-images", type=int, default=None, help="Maximum images to evaluate")
    
    args = parser.parse_args()
    
    results = evaluate_synthetic_images(
        real_dir=Path(args.real),
        fake_dir=Path(args.synthetic),
        output_dir=Path(args.out),
        max_images=args.max_images
    )
    
    print("\n=== Evaluation Results ===")
    print(f"FID: {results['fid']:.2f} (lower is better)")
    print(f"KID: {results['kid']:.4f} ± {results['kid_std']:.4f} (lower is better)")
    print(f"LPIPS: {results['lpips']:.4f} (lower is better)")
    print(f"Memorization Rate: {results['memorization']['memorization_rate']:.2%}")
    print(f"Mean Similarity: {results['memorization']['mean_similarity']:.4f}")



