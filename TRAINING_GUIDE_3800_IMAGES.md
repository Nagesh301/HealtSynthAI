# Training Guide: Using Your 3800 Images

This guide will help you prepare and train StyleGAN2-ADA on your 3800 images.

## Step 1: Prepare Your Images

You have two options:

### Option A: Use the Helper Script (Recommended)

```bash
# Basic usage - copies all images from your directory
python scripts/prepare_training_images.py /path/to/your/3800/images

# With options - resize to 256x256 and backup existing images
python scripts/prepare_training_images.py /path/to/your/3800/images \
    --target-dir data/images/real \
    --resize \
    --target-size 256 \
    --min-size 64
```

**What the script does:**
- ✅ Finds all images in your source directory (recursively)
- ✅ Validates each image (skips corrupted ones)
- ✅ Backs up existing images in `data/images/real_backup/`
- ✅ Optionally resizes images to target size
- ✅ Renames images to `img_00000.jpg`, `img_00001.jpg`, etc.
- ✅ Converts non-RGB images to RGB

### Option B: Manual Setup

1. **Backup current images** (optional):
   ```bash
   mv data/images/real data/images/real_backup
   ```

2. **Create new directory**:
   ```bash
   mkdir -p data/images/real
   ```

3. **Copy your images**:
   ```bash
   # If your images are in a single directory
   cp /path/to/your/images/*.{png,jpg,jpeg} data/images/real/
   
   # If your images are in subdirectories
   find /path/to/your/images -type f \( -name "*.png" -o -name "*.jpg" -o -name "*.jpeg" \) -exec cp {} data/images/real/ \;
   ```

4. **Verify image count**:
   ```bash
   ls -1 data/images/real/*.{png,jpg,jpeg} 2>/dev/null | wc -l
   ```

## Step 2: Verify Your Images

Check that all images are valid:

```bash
# Count images
find data/images/real -type f \( -name "*.png" -o -name "*.jpg" -o -name "*.jpeg" \) | wc -l

# Should show ~3800 images
```

## Step 3: Train StyleGAN2-ADA

For 3800 images, here are recommended settings:

### Recommended Configuration for 3800 Images

```bash
python -m src.stylegan2_ada train \
    --data data/images/real \
    --out models/stylegan2_ada_3800 \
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

### Key Settings Explained

- **`--image-size 256`**: Good balance of quality and speed. Use 512 for higher quality (needs more GPU memory)
- **`--batch-size 16`**: Adjust based on GPU memory (8 for 12GB, 16-32 for 24GB+)
- **`--total-kimg 25000`**: 25k images = ~6.5 epochs with 3800 images. Increase to 50k-100k for better results
- **`--ada-target 0.6`**: ADA helps with limited data. Increase to 0.7-0.8 if training is unstable

### Training Time Estimates

- **25k kimg** (~6.5 epochs): ~12-24 hours on GPU
- **50k kimg** (~13 epochs): ~24-48 hours on GPU
- **100k kimg** (~26 epochs): ~48-96 hours on GPU

## Step 4: Monitor Training

Training will create:
- `models/stylegan2_ada_3800/checkpoint.pt` - Full checkpoint
- `models/stylegan2_ada_3800/generator_ema.pt` - EMA generator (use for generation)
- `models/stylegan2_ada_3800/training_history.json` - Training metrics
- `models/stylegan2_ada_3800/samples/step_*.png` - Sample images during training

Monitor the training:
```bash
# Watch training progress
tail -f models/stylegan2_ada_3800/training_history.json

# Check sample images
ls -lt models/stylegan2_ada_3800/samples/ | head
```

## Step 5: Generate Images

After training, generate synthetic images:

```bash
python -m src.stylegan2_ada generate \
    --model models/stylegan2_ada_3800/generator_ema.pt \
    --out data/images/synthetic_3800 \
    --n 64 \
    --truncation-psi 0.7
```

## Step 6: Evaluate Quality

Evaluate your generated images:

```bash
python -m src.image_evaluation \
    --real data/images/real \
    --synthetic data/images/synthetic_3800 \
    --out reports/stylegan2_ada_3800 \
    --max-images 1000
```

## Tips for 3800 Images

### ✅ Best Practices

1. **Use ADA**: It's enabled by default and helps with limited data
2. **Train longer**: 50k-100k kimg for better quality
3. **Monitor for overfitting**: Check if synthetic images look too similar to training images
4. **Use EMA generator**: Always use `generator_ema.pt` for generation
5. **Adjust truncation**: Use ψ=0.7-0.9 for higher quality, ψ=1.0 for more diversity

### ⚠️ Common Issues

**Problem: Training is unstable**
- Solution: Increase `--ada-target` to 0.7-0.8
- Solution: Lower learning rates: `--lr-g 0.001 --lr-d 0.001`

**Problem: Mode collapse (same images generated)**
- Solution: Increase `--ada-target`
- Solution: Reduce `--pl-weight` to 1.0
- Solution: Increase batch size if possible

**Problem: Out of memory**
- Solution: Reduce `--batch-size` to 8 or 4
- Solution: Use `--image-size 128` instead of 256
- Solution: Disable `--mixed-precision` (though this uses more memory)

**Problem: Images look memorized (too similar to training data)**
- Solution: Train for fewer kimg (15k-20k)
- Solution: Increase augmentation (higher `--ada-target`)

## Quick Reference Commands

```bash
# 1. Prepare images
python scripts/prepare_training_images.py /path/to/your/images --resize --target-size 256

# 2. Verify
ls -1 data/images/real/*.{png,jpg,jpeg} 2>/dev/null | wc -l

# 3. Train
python -m src.stylegan2_ada train --data data/images/real --out models/stylegan2_ada_3800 --image-size 256 --batch-size 16 --total-kimg 50000

# 4. Generate
python -m src.stylegan2_ada generate --model models/stylegan2_ada_3800/generator_ema.pt --out data/images/synthetic --n 64

# 5. Evaluate
python -m src.image_evaluation --real data/images/real --synthetic data/images/synthetic --out reports
```

## Expected Results

With 3800 images and proper training:
- **FID**: 20-50 (lower is better, depends on image domain)
- **Training time**: 24-48 hours for 50k kimg on modern GPU
- **Quality**: Should generate diverse, realistic images similar to your training data

Good luck with your training! 🚀



