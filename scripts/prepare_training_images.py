#!/usr/bin/env python3
"""
Helper script to prepare and organize images for StyleGAN2-ADA training.

This script helps you:
1. Copy/organize your images into the training directory
2. Validate image formats and sizes
3. Optionally resize images to a target size
4. Create a backup of existing images
"""

import argparse
import shutil
from pathlib import Path
from PIL import Image
import sys


def validate_image(path: Path) -> bool:
    """Check if image is valid and can be opened."""
    try:
        img = Image.open(path)
        img.verify()
        return True
    except Exception:
        return False


def prepare_images(
    source_dir: str,
    target_dir: str = "data/images/real",
    backup_existing: bool = True,
    resize: bool = False,
    target_size: int = 256,
    min_size: int = 64,
    max_images: int = None
):
    """Prepare images for training."""
    
    source_path = Path(source_dir)
    target_path = Path(target_dir)
    
    if not source_path.exists():
        print(f"Error: Source directory '{source_dir}' does not exist!")
        return False
    
    # Find all images in source directory (recursive)
    image_extensions = {".png", ".jpg", ".jpeg", ".bmp", ".PNG", ".JPG", ".JPEG", ".BMP"}
    image_files = [
        p for p in source_path.rglob("*")
        if p.suffix in image_extensions and p.is_file()
    ]
    
    if len(image_files) == 0:
        print(f"Error: No images found in '{source_dir}'!")
        return False
    
    print(f"Found {len(image_files)} images in source directory")
    
    # Limit if specified
    if max_images:
        image_files = image_files[:max_images]
        print(f"Limiting to {max_images} images")
    
    # Backup existing images if requested
    if backup_existing and target_path.exists():
        existing_images = list(target_path.glob("*"))
        if existing_images:
            backup_path = target_path.parent / f"{target_path.name}_backup"
            print(f"Backing up {len(existing_images)} existing images to {backup_path}")
            if backup_path.exists():
                shutil.rmtree(backup_path)
            shutil.copytree(target_path, backup_path)
    
    # Create target directory
    target_path.mkdir(parents=True, exist_ok=True)
    
    # Copy and optionally resize images
    valid_count = 0
    invalid_count = 0
    skipped_count = 0
    
    print(f"\nProcessing images...")
    for idx, img_path in enumerate(image_files):
        if (idx + 1) % 100 == 0:
            print(f"  Processed {idx + 1}/{len(image_files)} images...")
        
        # Validate image
        if not validate_image(img_path):
            print(f"  Warning: Invalid image skipped: {img_path.name}")
            invalid_count += 1
            continue
        
        # Determine output filename
        output_name = f"img_{idx:05d}{img_path.suffix.lower()}"
        output_path = target_path / output_name
        
        try:
            # Open and process image
            img = Image.open(img_path)
            
            # Convert to RGB if needed
            if img.mode != "RGB":
                img = img.convert("RGB")
            
            # Check minimum size
            if min(img.size) < min_size:
                print(f"  Warning: Image too small ({img.size}), skipped: {img_path.name}")
                skipped_count += 1
                continue
            
            # Resize if requested
            if resize:
                img = img.resize((target_size, target_size), Image.LANCZOS)
            
            # Save
            img.save(output_path, quality=95)
            valid_count += 1
            
        except Exception as e:
            print(f"  Error processing {img_path.name}: {e}")
            invalid_count += 1
            continue
    
    print(f"\n=== Summary ===")
    print(f"Total images found: {len(image_files)}")
    print(f"Successfully copied: {valid_count}")
    print(f"Invalid/skipped: {invalid_count + skipped_count}")
    print(f"Target directory: {target_path.absolute()}")
    
    if valid_count > 0:
        print(f"\n✓ Ready for training! You can now train with:")
        print(f"  python -m src.stylegan2_ada train --data {target_dir}")
        return True
    else:
        print(f"\n✗ No valid images were copied. Please check your source directory.")
        return False


def main():
    parser = argparse.ArgumentParser(
        description="Prepare images for StyleGAN2-ADA training"
    )
    parser.add_argument(
        "source_dir",
        type=str,
        help="Source directory containing your images (can be nested)"
    )
    parser.add_argument(
        "--target-dir",
        type=str,
        default="data/images/real",
        help="Target directory for training images (default: data/images/real)"
    )
    parser.add_argument(
        "--no-backup",
        action="store_true",
        help="Don't backup existing images in target directory"
    )
    parser.add_argument(
        "--resize",
        action="store_true",
        help="Resize all images to target size"
    )
    parser.add_argument(
        "--target-size",
        type=int,
        default=256,
        help="Target image size if resizing (default: 256)"
    )
    parser.add_argument(
        "--min-size",
        type=int,
        default=64,
        help="Minimum image size to accept (default: 64)"
    )
    parser.add_argument(
        "--max-images",
        type=int,
        default=None,
        help="Maximum number of images to copy (default: all)"
    )
    
    args = parser.parse_args()
    
    success = prepare_images(
        source_dir=args.source_dir,
        target_dir=args.target_dir,
        backup_existing=not args.no_backup,
        resize=args.resize,
        target_size=args.target_size,
        min_size=args.min_size,
        max_images=args.max_images
    )
    
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()



