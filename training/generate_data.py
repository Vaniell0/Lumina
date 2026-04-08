"""
Generate training data by batch-rendering images through Lumina CLI.

Usage:
    python generate_data.py \
        --lumina-cli ./build/lumina_cli \
        --images-dir ~/datasets/images/ \
        --output-dir ~/datasets/lumina/ \
        --styles ascii,mosaic,stipple,hatching,contour,voronoi \
        --size 128 \
        --count 5000
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm


def rasterize_svg(svg_path: Path, size: int) -> np.ndarray | None:
    """Rasterize SVG to a NumPy array using OpenCV (via cairosvg or simple approach)."""
    # Try using cairosvg if available
    try:
        import cairosvg
        png_data = cairosvg.svg2png(
            url=str(svg_path),
            output_width=size,
            output_height=size,
        )
        arr = np.frombuffer(png_data, np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        return img
    except (ImportError, OSError):
        pass

    # Fallback: try ImageMagick (magick convert)
    try:
        tmp_png = svg_path.with_suffix(".tmp.png")
        subprocess.run(
            ["magick", str(svg_path), "-resize", f"{size}x{size}!", str(tmp_png)],
            capture_output=True, check=True,
        )
        img = cv2.imread(str(tmp_png))
        tmp_png.unlink(missing_ok=True)
        if img is not None:
            return img
    except (subprocess.CalledProcessError, FileNotFoundError):
        pass

    # Fallback: try Inkscape CLI
    try:
        tmp_png = svg_path.with_suffix(".tmp.png")
        subprocess.run(
            ["inkscape", str(svg_path), f"--export-filename={tmp_png}",
             f"-w{size}", f"-h{size}"],
            capture_output=True, check=True,
        )
        img = cv2.imread(str(tmp_png))
        tmp_png.unlink(missing_ok=True)
        return img
    except (subprocess.CalledProcessError, FileNotFoundError):
        pass

    return None


def generate_pair(
    lumina_cli: str,
    image_path: Path,
    style: str,
    output_dir: Path,
    size: int,
    index: int,
) -> bool:
    """Generate one (input, styled_output) pair."""
    # Prepare input: resize to target size
    img = cv2.imread(str(image_path))
    if img is None:
        return False

    resized = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)

    # Save resized input
    input_path = output_dir / "inputs" / f"{index:06d}.png"
    cv2.imwrite(str(input_path), resized)

    # Run Lumina CLI
    svg_path = output_dir / "tmp" / f"{index:06d}_{style}.svg"
    try:
        subprocess.run(
            [lumina_cli, style, str(input_path), "-o", str(svg_path)],
            capture_output=True, check=True, timeout=30,
        )
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
        print(f"  Lumina CLI failed for {image_path.name}: {e}", file=sys.stderr)
        return False

    # Rasterize SVG back to PNG
    rasterized = rasterize_svg(svg_path, size)
    if rasterized is None:
        print(f"  SVG rasterization failed for {svg_path}", file=sys.stderr)
        return False

    style_path = output_dir / style / f"{index:06d}.png"
    cv2.imwrite(str(style_path), rasterized)

    # Cleanup temp SVG
    svg_path.unlink(missing_ok=True)
    return True


def main():
    parser = argparse.ArgumentParser(description="Generate Lumina training data")
    parser.add_argument("--lumina-cli", required=True, help="Path to lumina_cli binary")
    parser.add_argument("--images-dir", required=True, help="Directory of source images")
    parser.add_argument("--output-dir", required=True, help="Output dataset directory")
    parser.add_argument("--styles", default="ascii,mosaic,stipple,hatching,contour,voronoi",
                        help="Comma-separated list of styles")
    parser.add_argument("--size", type=int, default=128, help="Image size (default: 128)")
    parser.add_argument("--count", type=int, default=5000, help="Number of pairs per style")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    images_dir = Path(args.images_dir)
    styles = args.styles.split(",")

    # Create directories
    (output_dir / "inputs").mkdir(parents=True, exist_ok=True)
    (output_dir / "tmp").mkdir(parents=True, exist_ok=True)
    for style in styles:
        (output_dir / style).mkdir(parents=True, exist_ok=True)

    # Collect source images
    exts = {".png", ".jpg", ".jpeg", ".bmp", ".tiff"}
    images = sorted([
        p for p in images_dir.iterdir()
        if p.suffix.lower() in exts
    ])

    if not images:
        print(f"No images found in {images_dir}", file=sys.stderr)
        sys.exit(1)

    print(f"Found {len(images)} source images")
    print(f"Generating {args.count} pairs for styles: {styles}")

    for style in styles:
        print(f"\n--- Style: {style} ---")
        generated = 0
        for i in tqdm(range(args.count), desc=style):
            img_path = images[i % len(images)]
            if generate_pair(args.lumina_cli, img_path, style,
                             output_dir, args.size, i):
                generated += 1

        print(f"Generated {generated}/{args.count} pairs for {style}")

    # Cleanup tmp dir
    tmp_dir = output_dir / "tmp"
    if tmp_dir.exists():
        for f in tmp_dir.iterdir():
            f.unlink()
        tmp_dir.rmdir()

    print("\nDone!")


if __name__ == "__main__":
    main()
