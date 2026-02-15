import argparse
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def _draw_random_shape(draw: ImageDraw.ImageDraw, image_size: int):
    shape_type = np.random.choice(["circle", "rectangle", "cross"])
    color = int(np.random.randint(80, 255))

    if shape_type == "circle":
        radius = np.random.randint(image_size // 10, image_size // 3)
        x = np.random.randint(radius, image_size - radius)
        y = np.random.randint(radius, image_size - radius)
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color)
    elif shape_type == "rectangle":
        x0, y0 = np.random.randint(0, image_size - image_size // 4, size=2)
        x1 = np.random.randint(x0 + image_size // 10, image_size)
        y1 = np.random.randint(y0 + image_size // 10, image_size)
        draw.rectangle((x0, y0, x1, y1), fill=color)
    else:  # cross
        thickness = np.random.randint(2, 6)
        x = np.random.randint(image_size // 4, 3 * image_size // 4)
        y = np.random.randint(image_size // 4, 3 * image_size // 4)
        draw.rectangle((x - thickness, 0, x + thickness, image_size), fill=color)
        draw.rectangle((0, y - thickness, image_size, y + thickness), fill=color)


def generate_sample_images(
    n: int = 200,
    image_size: int = 64,
    output_dir: str = "data/images/real",
    seed: int = 42,
):
    np.random.seed(seed)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    for idx in range(n):
        img = Image.new("L", (image_size, image_size), color=0)
        draw = ImageDraw.Draw(img)

        # Draw between 1 and 4 shapes
        for _ in range(np.random.randint(1, 5)):
            _draw_random_shape(draw, image_size)

        noise = (np.random.rand(image_size, image_size) * 15).astype(np.uint8)
        img = Image.fromarray(np.minimum(np.array(img) + noise, 255).astype(np.uint8))

        filename = out_path / f"sample_{idx:04d}.png"
        img.save(filename)

    print(f"Generated {n} sample grayscale images in {out_path.resolve()}")


def main():
    parser = argparse.ArgumentParser(description="Generate toy grayscale images for GAN demos.")
    parser.add_argument("--n", type=int, default=200, help="Number of images to generate")
    parser.add_argument("--size", type=int, default=64, help="Image size (square)")
    parser.add_argument("--out", type=str, default="data/images/real", help="Output directory")
    args = parser.parse_args()

    generate_sample_images(args.n, args.size, args.out)


if __name__ == "__main__":
    main()



