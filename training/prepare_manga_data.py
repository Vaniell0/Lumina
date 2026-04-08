"""
Download manga line art and create pseudo-pairs for MangaNet training.

Pseudo-pairs approach:
  - Clean manga line art = target
  - Degraded version (blur, color, noise) = input
  - Network learns to restore/produce clean manga from degraded input

Usage:
    # Download from Safebooru (monochrome lineart)
    python prepare_manga_data.py \
        --output-dir ~/datasets/manga_pseudo/ \
        --count 2000 \
        --size 256

    # Use local manga directory
    python prepare_manga_data.py \
        --source-dir ~/manga_images/ \
        --output-dir ~/datasets/manga_pseudo/ \
        --size 256
"""

import argparse
import io
import os
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np

try:
    import requests
except ImportError:
    requests = None


# ── Degradation pipeline ──────────────────────────────────────────

def degrade_gaussian_blur(img: np.ndarray) -> np.ndarray:
    """Apply random Gaussian blur."""
    sigma = random.uniform(0.5, 2.5)
    return cv2.GaussianBlur(img, (0, 0), sigma)


def degrade_add_color(img: np.ndarray) -> np.ndarray:
    """Add random color tint to grayscale manga."""
    h, w = img.shape[:2]
    # Random base color
    hue = random.randint(0, 179)
    sat = random.randint(20, 80)

    # Create colored overlay
    color = np.zeros((h, w, 3), dtype=np.uint8)
    color[:, :] = [hue, sat, 180]
    color_bgr = cv2.cvtColor(color, cv2.COLOR_HSV2BGR)

    # Blend: keep dark lines, tint light areas
    if len(img.shape) == 2:
        img_3ch = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    else:
        img_3ch = img

    alpha = random.uniform(0.1, 0.3)
    result = cv2.addWeighted(img_3ch, 1.0 - alpha, color_bgr, alpha, 0)
    return result


def degrade_add_gradient(img: np.ndarray) -> np.ndarray:
    """Add random color gradient overlay."""
    h, w = img.shape[:2]
    if len(img.shape) == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    # Random gradient direction
    c1 = np.array([random.randint(150, 255)] * 3, dtype=np.float32)
    c2 = np.array([random.randint(150, 255)] * 3, dtype=np.float32)
    c1[random.randint(0, 2)] = random.randint(100, 200)
    c2[random.randint(0, 2)] = random.randint(100, 200)

    if random.random() < 0.5:
        # Horizontal gradient
        grad = np.linspace(0, 1, w, dtype=np.float32).reshape(1, w, 1)
    else:
        # Vertical gradient
        grad = np.linspace(0, 1, h, dtype=np.float32).reshape(h, 1, 1)

    gradient = (c1 * (1 - grad) + c2 * grad).astype(np.uint8)
    gradient = np.broadcast_to(gradient, (h, w, 3)).copy()

    alpha = random.uniform(0.1, 0.3)
    return cv2.addWeighted(img, 1.0 - alpha, gradient, alpha, 0)


def degrade_noise(img: np.ndarray) -> np.ndarray:
    """Add Gaussian noise."""
    sigma = random.uniform(3, 12)
    noise = np.random.randn(*img.shape).astype(np.float32) * sigma
    noisy = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return noisy


def degrade_jpeg(img: np.ndarray) -> np.ndarray:
    """Simulate JPEG compression artifacts."""
    quality = random.randint(30, 65)
    _, encoded = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return cv2.imdecode(encoded, cv2.IMREAD_COLOR if len(img.shape) == 3 else cv2.IMREAD_GRAYSCALE)


def degrade_downscale(img: np.ndarray) -> np.ndarray:
    """Downscale then upscale to lose detail."""
    h, w = img.shape[:2]
    scale = random.uniform(0.35, 0.65)
    small = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def degrade_brightness_contrast(img: np.ndarray) -> np.ndarray:
    """Random brightness/contrast adjustment."""
    alpha = random.uniform(0.7, 1.3)  # contrast
    beta = random.randint(-25, 25)     # brightness
    return np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)


def degrade_invert_partial(img: np.ndarray) -> np.ndarray:
    """Partially reduce contrast (fade towards gray)."""
    gray_val = random.randint(100, 180)
    alpha = random.uniform(0.15, 0.45)
    result = img.astype(np.float32) * alpha + gray_val * (1 - alpha)
    return np.clip(result, 0, 255).astype(np.uint8)


ALL_DEGRADATIONS = [
    degrade_gaussian_blur,
    degrade_add_color,
    degrade_add_gradient,
    degrade_noise,
    degrade_jpeg,
    degrade_downscale,
    degrade_brightness_contrast,
    degrade_invert_partial,
]


def apply_random_degradation(img: np.ndarray) -> np.ndarray:
    """Apply 2-4 random degradations to create a pseudo-photo."""
    n_ops = random.randint(2, 4)
    ops = random.sample(ALL_DEGRADATIONS, min(n_ops, len(ALL_DEGRADATIONS)))

    result = img.copy()
    for op in ops:
        result = op(result)

    # Ensure 3-channel output
    if len(result.shape) == 2:
        result = cv2.cvtColor(result, cv2.COLOR_GRAY2BGR)

    return result


# ── Download from Safebooru ───────────────────────────────────────

SAFEBOORU_API = "https://safebooru.org/index.php"


def download_manga_images(output_dir: Path, count: int, size: int,
                          tags: str = "monochrome lineart") -> list[Path]:
    """Download monochrome line art from Safebooru."""
    if requests is None:
        print("Error: 'requests' package required for downloading. "
              "Use --source-dir with local images instead.", file=sys.stderr)
        sys.exit(1)

    raw_dir = output_dir / "raw_manga"
    raw_dir.mkdir(parents=True, exist_ok=True)

    existing = list(raw_dir.glob("*.png")) + list(raw_dir.glob("*.jpg"))
    if len(existing) >= count:
        print(f"Already have {len(existing)} images in {raw_dir}, skipping download")
        return sorted(existing)[:count]

    print(f"Downloading {count} images (tags: {tags}) from Safebooru...", flush=True)

    downloaded = list(existing)
    page = 0
    retries = 0
    per_page = 100

    while len(downloaded) < count:
        params = {
            "page": "dapi",
            "s": "post",
            "q": "index",
            "tags": tags,
            "limit": per_page,
            "pid": page,
            "json": 1,
        }

        try:
            resp = requests.get(SAFEBOORU_API, params=params, timeout=60)
            resp.raise_for_status()
            posts = resp.json()
        except Exception as e:
            print(f"  API error on page {page}: {e}", file=sys.stderr)
            retries += 1
            if retries > 5:
                page += 1
                retries = 0
            if page > 50:
                break
            time.sleep(5 + retries * 3)
            continue

        if not posts:
            print(f"  No more results after page {page}")
            break

        for post in posts:
            if len(downloaded) >= count:
                break

            file_url = post.get("file_url", "")
            if not file_url:
                continue

            # Skip very small images
            pw = post.get("width", 0)
            ph = post.get("height", 0)
            if pw < size or ph < size:
                continue

            img_url = file_url
            ext = Path(post.get("image", "img.jpg")).suffix or ".jpg"
            local_path = raw_dir / f"{post['id']}{ext}"

            if local_path.exists():
                downloaded.append(local_path)
                continue

            try:
                img_resp = requests.get(img_url, timeout=60)
                img_resp.raise_for_status()
                local_path.write_bytes(img_resp.content)
                downloaded.append(local_path)

                if len(downloaded) % 50 == 0:
                    print(f"  Downloaded {len(downloaded)}/{count}", flush=True)
            except Exception as e:
                print(f"  Download failed for {post['id']}: {e}", file=sys.stderr)
                continue

            time.sleep(0.3)  # rate limit

        page += 1
        time.sleep(1)

    print(f"Downloaded {len(downloaded)} images")
    return sorted(downloaded)[:count]


# ── Tinting ───────────────────────────────────────────────────────

def create_tinted_manga(img_bgr: np.ndarray, saturation_keep: float = 0.2) -> np.ndarray:
    """Desaturate to ~20% keeping the hue — subtle tinted manga look."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 1] *= saturation_keep
    hsv = np.clip(hsv, 0, 255).astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


# (hue, saturation) pairs for tinting grayscale sources
TINT_PALETTE = [
    (15, 30),    # sepia
    (110, 25),   # cool blue
    (25, 20),    # amber
    (170, 15),   # soft pink
    (90, 10),    # muted green
    (0, 0),      # no tint (stay grayscale)
]


def apply_random_tint(gray_bgr: np.ndarray) -> np.ndarray:
    """Apply a random tint from palette to a grayscale-content BGR image."""
    hue, sat = random.choice(TINT_PALETTE)
    if sat == 0:
        return gray_bgr
    hsv = cv2.cvtColor(gray_bgr, cv2.COLOR_BGR2HSV)
    hsv[:, :, 0] = hue
    hsv[:, :, 1] = sat
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def _is_grayscale(img_bgr: np.ndarray) -> bool:
    """Check if a BGR image is effectively grayscale."""
    b, g, r = cv2.split(img_bgr)
    return np.allclose(b, g, atol=5) and np.allclose(g, r, atol=5)


# ── Create pseudo-pairs ───────────────────────────────────────────

def create_pseudo_pairs(
    source_images: list[Path],
    output_dir: Path,
    size: int,
    pairs_per_image: int = 3,
    saturation_keep: float = 0.2,
):
    """Create degraded/clean pairs from manga images with tinted targets."""
    inputs_dir = output_dir / "inputs"
    targets_dir = output_dir / "manga"
    inputs_dir.mkdir(parents=True, exist_ok=True)
    targets_dir.mkdir(parents=True, exist_ok=True)

    idx = 0
    for img_path in source_images:
        img = cv2.imread(str(img_path))
        if img is None:
            continue

        h, w = img.shape[:2]
        if min(h, w) < size:
            continue

        # Random crops from the image
        for _ in range(pairs_per_image):
            # Random crop position
            crop_size = min(h, w)
            if crop_size > size * 2:
                crop_size = random.randint(size, min(crop_size, size * 3))

            cy = random.randint(0, h - crop_size)
            cx = random.randint(0, w - crop_size)
            crop = img[cy:cy + crop_size, cx:cx + crop_size]

            # Skip too white or too black crops
            mean_val = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).mean()
            if mean_val > 210 or mean_val < 20:
                continue

            # Resize to target size (Lanczos to preserve thin lines)
            clean = cv2.resize(crop, (size, size), interpolation=cv2.INTER_LANCZOS4)

            # Target: tinted manga
            target = create_tinted_manga(clean, saturation_keep=saturation_keep)
            if _is_grayscale(clean):
                target = apply_random_tint(target)

            # Input: degraded version
            degraded = apply_random_degradation(target)
            degraded = cv2.resize(degraded, (size, size))

            fname = f"{idx:06d}.png"
            cv2.imwrite(str(inputs_dir / fname), degraded)
            cv2.imwrite(str(targets_dir / fname), target)
            idx += 1

    print(f"Created {idx} pseudo-pairs in {output_dir}")
    return idx


def main():
    parser = argparse.ArgumentParser(description="Prepare manga pseudo-pairs for training")
    parser.add_argument("--source-dir", type=str, default=None,
                        help="Local directory with manga images (skip download)")
    parser.add_argument("--output-dir", required=True,
                        help="Output dataset directory")
    parser.add_argument("--tags", default="monochrome lineart",
                        help="Safebooru tags for download (default: 'monochrome lineart')")
    parser.add_argument("--count", type=int, default=2000,
                        help="Number of source images to download (default: 2000)")
    parser.add_argument("--size", type=int, default=192,
                        help="Output image size (default: 192)")
    parser.add_argument("--pairs-per-image", type=int, default=3,
                        help="Number of degradation variants per source image (default: 3)")
    parser.add_argument("--saturation-keep", type=float, default=0.2,
                        help="Target saturation retention (default: 0.2 = 20%%)")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.source_dir:
        # Use local images
        source_dir = Path(args.source_dir)
        exts = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
        source_images = sorted([
            p for p in source_dir.iterdir()
            if p.suffix.lower() in exts
        ])
        print(f"Found {len(source_images)} local manga images")
    else:
        # Download from Safebooru
        source_images = download_manga_images(output_dir, args.count, args.size, args.tags)

    if not source_images:
        print("No source images available!", file=sys.stderr)
        sys.exit(1)

    n_pairs = create_pseudo_pairs(
        source_images, output_dir, args.size, args.pairs_per_image,
        saturation_keep=args.saturation_keep,
    )

    print(f"\nDone! {n_pairs} pairs ready for training.")
    print(f"  Inputs:  {output_dir / 'inputs'}")
    print(f"  Targets: {output_dir / 'manga'}")
    print(f"\nTrain with:")
    print(f"  python train.py --model-type manga --data-dir {output_dir} "
          f"--size {args.size} --epochs 200")


if __name__ == "__main__":
    main()
