"""Download real-world photos for GAN training (photo→manga).

Uses Lorem Picsum API (~1000 high-quality Unsplash photos) and
optionally COCO val2017 (5000 diverse photos).

Usage:
    python download_photos.py --output-dir data/photos --size 256
    python download_photos.py --output-dir data/photos --size 256 --coco
"""

import argparse
import io
import json
import os
import sys
import time
import zipfile
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import cv2
import numpy as np

try:
    import requests
except ImportError:
    print("pip install requests", file=sys.stderr)
    sys.exit(1)


# --- Lorem Picsum (Unsplash photos via API) ---

PICSUM_LIST = "https://picsum.photos/v2/list"


def download_picsum(output_dir: Path, size: int, max_images: int = 1100):
    """Download photos from Lorem Picsum (backed by Unsplash)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    existing = set(f.stem for f in output_dir.glob("picsum_*.png"))

    all_photos = []
    page = 1
    while len(all_photos) < max_images:
        resp = requests.get(PICSUM_LIST, params={"page": page, "limit": 100}, timeout=30)
        if resp.status_code != 200 or not resp.json():
            break
        all_photos.extend(resp.json())
        page += 1
        time.sleep(0.3)

    print(f"Picsum: {len(all_photos)} photos in catalog")

    downloaded = 0
    skipped = 0

    def _download_one(photo):
        pid = photo["id"]
        fname = f"picsum_{pid}"
        if fname in existing:
            return "skip"

        # Use picsum resize endpoint
        url = f"https://picsum.photos/id/{pid}/{size}/{size}"
        try:
            r = requests.get(url, timeout=30)
            if r.status_code != 200:
                return "fail"
            arr = np.frombuffer(r.content, np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img is None:
                return "fail"
            cv2.imwrite(str(output_dir / f"{fname}.png"), img)
            return "ok"
        except Exception:
            return "fail"

    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = {pool.submit(_download_one, p): p for p in all_photos}
        for future in as_completed(futures):
            result = future.result()
            if result == "ok":
                downloaded += 1
            elif result == "skip":
                skipped += 1
            if (downloaded + skipped) % 100 == 0:
                print(f"  Picsum: {downloaded} downloaded, {skipped} skipped", flush=True)

    print(f"Picsum done: {downloaded} new, {skipped} existed")
    return downloaded + skipped


# --- COCO val2017 (5000 diverse photos) ---

COCO_URL = "http://images.cocodataset.org/zips/val2017.zip"


def _download_large_file(url: str, dest: Path, max_retries: int = 5) -> bool:
    """Download a large file with resume support and retries."""
    for attempt in range(max_retries):
        try:
            # Resume from where we left off
            downloaded = dest.stat().st_size if dest.exists() else 0
            headers = {"Range": f"bytes={downloaded}-"} if downloaded > 0 else {}

            resp = requests.get(url, stream=True, timeout=300, headers=headers)
            if resp.status_code == 416:
                # Range not satisfiable — file already complete
                return True
            resp.raise_for_status()

            total = int(resp.headers.get("content-length", 0)) + downloaded
            mode = "ab" if downloaded > 0 else "wb"
            if downloaded > 0:
                print(f"  Resuming from {downloaded // (1024*1024)}MB")

            with open(dest, mode) as f:
                for chunk in resp.iter_content(chunk_size=1024 * 1024):
                    f.write(chunk)
                    downloaded += len(chunk)
                    if total > 0:
                        pct = downloaded * 100 // total
                        mb = downloaded // (1024 * 1024)
                        total_mb = total // (1024 * 1024)
                        print(f"\r  COCO: {mb}MB / {total_mb}MB ({pct}%)",
                              end="", flush=True)
            print()
            return True

        except (requests.ConnectionError, requests.Timeout) as e:
            print(f"\n  Attempt {attempt+1}/{max_retries} failed: {e}")
            time.sleep(5 * (attempt + 1))

    return False


def download_coco(output_dir: Path, size: int):
    """Download COCO val2017 (5000 photos, ~1GB zip)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    existing = list(output_dir.glob("coco_*.png"))
    if len(existing) >= 4000:
        print(f"COCO: already have {len(existing)} images, skipping")
        return len(existing)

    zip_path = output_dir.parent / "coco_val2017.zip"

    if not zip_path.exists() or zip_path.stat().st_size < 800_000_000:
        print("Downloading COCO val2017 (~1GB)...")
        if not _download_large_file(COCO_URL, zip_path):
            print("  COCO download failed after all retries")
            return 0

    print("Extracting and resizing COCO images...")
    count = 0
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = [n for n in zf.namelist() if n.endswith((".jpg", ".png"))]
        for name in names:
            stem = Path(name).stem
            out_path = output_dir / f"coco_{stem}.png"
            if out_path.exists():
                count += 1
                continue

            data = zf.read(name)
            arr = np.frombuffer(data, np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img is None:
                continue

            # Center crop to square, then resize
            h, w = img.shape[:2]
            s = min(h, w)
            y0 = (h - s) // 2
            x0 = (w - s) // 2
            crop = img[y0:y0+s, x0:x0+s]
            resized = cv2.resize(crop, (size, size), interpolation=cv2.INTER_LANCZOS4)
            cv2.imwrite(str(out_path), resized)
            count += 1

            if count % 500 == 0:
                print(f"  COCO: {count} processed", flush=True)

    print(f"COCO done: {count} images")
    # Clean up zip
    if zip_path.exists() and count > 4000:
        zip_path.unlink()
        print("  Removed zip archive")
    return count


def main():
    parser = argparse.ArgumentParser(description="Download real photos for GAN training")
    parser.add_argument("--output-dir", default="data/photos",
                        help="Output directory (default: data/photos)")
    parser.add_argument("--size", type=int, default=256,
                        help="Output image size (default: 256)")
    parser.add_argument("--coco", action="store_true",
                        help="Also download COCO val2017 (5000 photos, ~1GB)")
    parser.add_argument("--picsum-only", action="store_true",
                        help="Only download from Picsum (~1000 photos)")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    total = 0

    # Always download Picsum (fast, ~1000 photos)
    total += download_picsum(output_dir, args.size)

    # COCO for more diversity
    if args.coco or not args.picsum_only:
        total += download_coco(output_dir, args.size)

    print(f"\nTotal photos: {total}")
    print(f"Location: {output_dir}")
    n_files = len(list(output_dir.glob("*.png")))
    print(f"Files on disk: {n_files}")


if __name__ == "__main__":
    main()
