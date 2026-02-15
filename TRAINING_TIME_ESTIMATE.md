# Training Time Estimates for 3,875 Images

## Your Setup
- **Images**: 3,875 medical images (chest X-rays)
- **GPU**: NVIDIA GeForce RTX 2050
- **VRAM**: 3.8 GB
- **Image Size**: 256×256 (recommended for your GPU)

## Recommended Configuration

**Batch Size**: 8 (optimized for 3.8GB VRAM)
- Larger batch sizes (16+) will cause out-of-memory errors
- Batch size 8 is safe and efficient for your GPU

## Training Time Estimates

### Option 1: 25k kimg (~6.5 epochs) - Minimum Viable
- **Total Steps**: ~3,125 steps
- **Estimated Time**: **10-15 hours**
- **Quality**: Basic, may show some artifacts
- **Use Case**: Quick test run

### Option 2: 50k kimg (~13 epochs) - **RECOMMENDED** ⭐
- **Total Steps**: ~6,250 steps
- **Estimated Time**: **20-30 hours** (~1 day)
- **Quality**: Good quality, diverse images
- **Use Case**: Production training

### Option 3: 100k kimg (~26 epochs) - High Quality
- **Total Steps**: ~12,500 steps
- **Estimated Time**: **40-60 hours** (~2-3 days)
- **Quality**: Excellent quality, best results
- **Use Case**: Final model for deployment

## Quick Start Command

```bash
# Run the training script
./train_gpu_3800.sh

# Or manually:
python -m src.stylegan2_ada train \
    --data data/images/real \
    --out models/stylegan2_ada_3800 \
    --image-size 256 \
    --batch-size 8 \
    --total-kimg 50000 \
    --lr-g 0.002 \
    --lr-d 0.002 \
    --r1-gamma 10.0 \
    --pl-weight 2.0 \
    --ada-target 0.6 \
    --ema-decay 0.999 \
    --seed 42 \
    --mixed-precision
```

## Time Breakdown

**Per Step**: ~1.0-1.5 seconds
- Generator forward: ~0.3s
- Discriminator forward: ~0.3s
- Backward passes: ~0.4s
- Augmentation/overhead: ~0.2s

**Per Epoch**: ~1.5-2 hours
- 3,875 images ÷ 8 batch size = ~484 steps per epoch
- 484 steps × ~1.2s = ~580 seconds = ~10 minutes per epoch
- Actually closer to 1.5-2 hours due to checkpointing, logging, etc.

## Memory Usage

With batch_size=8 and image_size=256:
- **Generator**: ~1.5 GB
- **Discriminator**: ~1.5 GB
- **Activations/Gradients**: ~0.5 GB
- **Optimizer states**: ~0.3 GB
- **Total**: ~3.8 GB (fits perfectly!)

## Tips to Speed Up Training

1. **Use Mixed Precision**: Already enabled (`--mixed-precision`)
   - Saves ~30% memory, ~20% faster

2. **Reduce Image Size** (if quality allows):
   - 128×128: ~2x faster, ~4x less memory
   - 256×256: Good balance (current setting)

3. **Reduce Regularization Frequency**:
   - R1 every 32 steps instead of 16 (saves compute)
   - PL every 32 steps instead of 16

4. **Train Overnight**: Let it run while you sleep!

## Monitoring Progress

```bash
# Watch training logs
tail -f models/stylegan2_ada_3800/training_history.json

# Check GPU usage
watch -n 1 nvidia-smi

# View sample images
ls -lt models/stylegan2_ada_3800/samples/ | head
```

## Checkpointing

Training saves checkpoints every 2000 kimg (~2.5 hours):
- `checkpoint.pt` - Full state
- `generator_ema.pt` - EMA generator (use for generation)
- `samples/step_*.png` - Sample images

You can stop and resume training anytime!

## Expected Results Timeline

- **After 10k kimg** (~2.5 hours): Basic shapes visible
- **After 25k kimg** (~10 hours): Recognizable images
- **After 50k kimg** (~20 hours): Good quality, diverse
- **After 100k kimg** (~40 hours): Excellent quality

## Recommendation

**Start with 50k kimg** (~20-30 hours):
- Good balance of quality and time
- Can evaluate and decide if more training needed
- Usually sufficient for most use cases

If results are good, you can stop early. If you need better quality, continue to 100k kimg.



