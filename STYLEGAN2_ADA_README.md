# StyleGAN2-ADA Implementation Guide

This document describes the improved StyleGAN2-ADA implementation for high-quality synthetic image generation.

## Overview

The StyleGAN2-ADA implementation provides:
- **Photorealistic image generation** with minimal artifacts
- **Adaptive Discriminator Augmentation (ADA)** for stable training on limited data
- **R1 regularization** and **Path Length regularization** for improved quality
- **Exponential Moving Average (EMA)** for better sampling
- **Comprehensive evaluation metrics** (FID, KID, LPIPS, memorization checks)

## Architecture

### Generator
- **Mapping Network**: 8-layer MLP (512 → 512) mapping latent z to w-space
- **Style Modulation**: Per-conv adaptive modulation with demodulation (StyleGAN2)
- **Progressive Synthesis**: 4×4 → 8×8 → ... → target resolution (256×256 or 512×512)
- **Noise Injection**: Learned per-pixel noise per conv block

### Discriminator
- **StyleGAN2-style architecture**: Residual blocks with downsampling
- **Minibatch stddev layer**: Improves diversity
- **Mirror of generator structure**

## Key Features

### 1. Adaptive Discriminator Augmentation (ADA)
- Automatically adjusts augmentation probability based on discriminator overfitting
- Augmentation pool includes:
  - Rotation (±8-12°)
  - Translation (±8-12%)
  - Scale (0.9-1.1)
  - Brightness/Contrast jitter (±10-15%)
  - Gaussian blur
  - Additive Gaussian noise

### 2. Regularization
- **R1 Gradient Penalty**: Applied to real images (γ=10.0) to prevent discriminator overfitting
- **Path Length Regularization**: Stabilizes generator mapping (weight=2.0)

### 3. Exponential Moving Average (EMA)
- Maintains EMA of generator weights (decay=0.999)
- Used for final sampling to improve quality

### 4. Truncation Trick
- Applies truncation in w-space (ψ=0.6-0.9) for quality vs diversity tradeoff
- Higher ψ = higher quality, lower diversity

## Usage

### Training

```bash
python -m src.stylegan2_ada train \
    --data data/images/real \
    --out models/stylegan2_ada \
    --image-size 256 \
    --batch-size 16 \
    --total-kimg 25000 \
    --lr-g 0.002 \
    --lr-d 0.002 \
    --r1-gamma 10.0 \
    --pl-weight 2.0 \
    --ada-target 0.6 \
    --ema-decay 0.999 \
    --seed 42 \
    --mixed-precision
```

### Key Parameters

- `--image-size`: Target resolution (256 or 512)
- `--batch-size`: Batch size (16-32 recommended, adjust based on GPU memory)
- `--total-kimg`: Total training images in thousands (25k baseline, 50k-250k for better results)
- `--lr-g`, `--lr-d`: Learning rates for generator and discriminator (0.002 default)
- `--r1-gamma`: R1 regularization weight (10.0 default)
- `--pl-weight`: Path length regularization weight (2.0 default)
- `--ada-target`: ADA target probability (0.6 default)
- `--ema-decay`: EMA decay rate (0.999 default)
- `--mixed-precision`: Use mixed precision training (faster, less memory)

### Generation

```bash
python -m src.stylegan2_ada generate \
    --model models/stylegan2_ada/checkpoint.pt \
    --out data/images/synthetic \
    --n 64 \
    --truncation-psi 0.7 \
    --seed 42
```

### Evaluation

```bash
python -m src.image_evaluation \
    --real data/images/real \
    --synthetic data/images/synthetic \
    --out reports \
    --max-images 1000
```

This computes:
- **FID** (Fréchet Inception Distance): Lower is better
- **KID** (Kernel Inception Distance): Lower is better
- **LPIPS** (Learned Perceptual Image Patch Similarity): Lower is better
- **Memorization checks**: Nearest neighbor similarity analysis

## Model Size

For 256×256 images:
- **Generator**: ~25-30M parameters
- **Discriminator**: ~25-30M parameters
- **Total**: ~50-60M parameters
- **Checkpoint size**: ~200-300 MB (includes optimizer states and EMA)

## Training Tips

### For Limited Data (< 10k images)
- Use ADA (enabled by default)
- Reduce `--total-kimg` to 10k-15k to avoid overfitting
- Increase `--ada-target` to 0.7-0.8 if training is unstable

### For Large Datasets (> 50k images)
- Increase `--total-kimg` to 50k-250k
- Can reduce `--ada-target` to 0.4-0.5
- Increase `--batch-size` if GPU memory allows

### For High Quality
- Train longer (50k-100k kimg)
- Use `--truncation-psi 0.8-0.9` for generation
- Monitor FID during training

### Troubleshooting

**Mode collapse:**
- Increase ADA probability
- Reduce generator learning rate
- Increase batch size

**Discriminator overfitting:**
- Increase `--ada-target`
- Increase `--r1-gamma`
- Add dropout in discriminator

**Training instability:**
- Lower learning rates
- Reduce regularization weights
- Use gradient clipping
- Check for NaNs

**Memorization:**
- Decrease training duration
- Add more augmentation
- Use differential privacy techniques if needed

## Hardware Requirements

- **GPU**: 12-24 GB VRAM recommended
- **Resolution 256×256**: ~12 GB VRAM with batch_size=16
- **Resolution 512×512**: ~24 GB VRAM with batch_size=8
- **Mixed Precision**: Reduces memory usage by ~30-40%

## Output Files

Training produces:
- `checkpoint.pt`: Full training checkpoint
- `generator_ema.pt`: EMA generator weights (use for generation)
- `training_history.json`: Training metrics over time
- `samples/step_*.png`: Sample grids during training

## Comparison with Simple DCGAN

| Feature | Simple DCGAN | StyleGAN2-ADA |
|---------|--------------|---------------|
| Architecture | Basic conv layers | Style modulation, mapping network |
| Training Stability | Moderate | High (with ADA) |
| Quality | Good | Excellent |
| Data Efficiency | Requires more data | Works with limited data |
| Regularization | None | R1 + Path Length |
| Augmentation | None | Adaptive (ADA) |
| EMA | No | Yes |
| Parameters | ~6.6M | ~50-60M |
| Training Time | Faster | Slower but better results |

## Next Steps

1. **Train on your dataset**: Prepare images in `data/images/real/`
2. **Monitor training**: Check `training_history.json` and sample images
3. **Evaluate quality**: Run evaluation metrics periodically
4. **Generate samples**: Use EMA generator for best results
5. **Iterate**: Adjust hyperparameters based on results

## References

- StyleGAN2: Karras et al., "Analyzing and Improving the Image Quality of StyleGAN", CVPR 2020
- StyleGAN2-ADA: Karras et al., "Training Generative Adversarial Networks with Limited Data", NeurIPS 2020



