#!/bin/bash
# GPU Training Script for 3875 Images
# Optimized for NVIDIA GeForce RTX 2050 (3.8 GB VRAM)

echo "=== StyleGAN2-ADA Training on GPU ==="
echo "Images: 3875"
echo "GPU: NVIDIA GeForce RTX 2050 (3.8 GB)"
echo ""

# Check GPU availability
python -c "import torch; assert torch.cuda.is_available(), 'CUDA not available!'; print(f'✓ GPU: {torch.cuda.get_device_name(0)}')" || exit 1

# Training configuration optimized for 3.8GB GPU
python -m src.stylegan2_ada train \
    --data data/images/real \
    --out models/stylegan2_ada_3800 \
    --image-size 256 \
    --batch-size 8 \
    --total-kimg 50000 \
    # Note: 50k kimg = 50,000 images processed = ~13 epochs with 3875 images
    --lr-g 0.002 \
    --lr-d 0.002 \
    --r1-gamma 10.0 \
    --pl-weight 2.0 \
    --ada-target 0.6 \
    --ema-decay 0.999 \
    --seed 42 \
    --mixed-precision

echo ""
echo "Training complete! Generate images with:"
echo "python -m src.stylegan2_ada generate --model models/stylegan2_ada_3800/generator_ema.pt --out data/images/synthetic --n 64"

