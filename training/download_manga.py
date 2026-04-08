"""
Download catalogized manga pages from Safebooru for MangaNet training.

Downloads actual manga pages (not illustrations) using specific tag combinations.
Organizes by category for quality control.

Usage:
    python download_manga.py --output-dir ~/datasets/manga_raw --limit 5000
    python download_manga.py --output-dir ~/datasets/manga_raw --category screentone --limit 2000
    python download_manga.py --output-dir ~/datasets/manga_raw --all
"""

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

try:
    import requests
except ImportError:
    print("pip install requests", file=sys.stderr)
    sys.exit(1)

try:
    import cv2
    import numpy as np
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False

SAFEBOORU_API = "https://safebooru.org/index.php"
PER_PAGE = 100
RATE_LIMIT = 0.4  # seconds between requests
MIN_SIZE = 400    # minimum dimension in pixels

# ── Tag categories — each targets a specific manga style ──────────

CATEGORIES = {
    "screentone": {
        "tags": "comic monochrome screentone",
        "desc": "Manga pages with screentone shading",
        "target": 3000,
    },
    "ink_lineart": {
        "tags": "comic monochrome lineart",
        "desc": "Clean ink line art manga pages",
        "target": 2000,
    },
    "manga_panels": {
        "tags": "manga_(medium) monochrome",
        "desc": "General manga medium pages",
        "target": 3000,
    },
    "greyscale_comic": {
        "tags": "comic greyscale",
        "desc": "Greyscale manga/comic pages",
        "target": 2000,
    },
    "hatching": {
        "tags": "comic monochrome hatching",
        "desc": "Manga with hatching/crosshatching",
        "target": 1000,
    },
    "spot_blacks": {
        "tags": "comic monochrome high_contrast",
        "desc": "High contrast manga with spot blacks",
        "target": 1500,
    },
    "sketch_manga": {
        "tags": "comic monochrome sketch",
        "desc": "Manga-style sketches and drafts",
        "target": 1000,
    },
    "tone_gradient": {
        "tags": "comic monochrome gradient",
        "desc": "Manga with gradient tones",
        "target": 1000,
    },
    "doujinshi": {
        "tags": "doujinshi monochrome",
        "desc": "Doujinshi (self-published manga)",
        "target": 2000,
    },
    "4koma": {
        "tags": "4koma monochrome",
        "desc": "4-panel manga strips",
        "target": 1500,
    },
}


def fetch_posts(tags: str, page: int) -> list[dict]:
    """Fetch a page of posts from Safebooru API."""
    params = {
        "page": "dapi",
        "s": "post",
        "q": "index",
        "tags": tags,
        "limit": PER_PAGE,
        "pid": page,
        "json": 1,
    }
    try:
        resp = requests.get(SAFEBOORU_API, params=params, timeout=60)
        resp.raise_for_status()
        data = resp.json()
        return data if isinstance(data, list) else []
    except Exception as e:
        print(f"  API error page {page}: {e}", file=sys.stderr)
        return []


def is_valid_manga(post: dict) -> bool:
    """Filter for actual manga pages, not illustrations."""
    w = post.get("width", 0)
    h = post.get("height", 0)

    # Skip too small
    if w < MIN_SIZE or h < MIN_SIZE:
        return False

    # Skip extreme aspect ratios (likely banners/headers)
    ratio = max(w, h) / max(min(w, h), 1)
    if ratio > 4.0:
        return False

    # Skip if tagged as non-manga
    tags = post.get("tags", "")
    skip_tags = {"photo", "realistic", "3d", "animated", "video", "animated_gif"}
    if any(t in tags.split() for t in skip_tags):
        return False

    return True


def download_image(url: str, path: Path) -> bool:
    """Download image and validate."""
    try:
        resp = requests.get(url, timeout=60)
        resp.raise_for_status()

        # Check content type
        ct = resp.headers.get("content-type", "")
        if "image" not in ct and "octet" not in ct:
            return False

        # Check size (skip tiny files)
        if len(resp.content) < 10_000:
            return False

        path.write_bytes(resp.content)

        # Validate with OpenCV if available
        if HAS_CV2:
            img = cv2.imread(str(path))
            if img is None:
                path.unlink()
                return False

        return True
    except Exception:
        return False


def download_category(
    category: str,
    config: dict,
    output_dir: Path,
    limit: int,
    seen_ids: set,
) -> int:
    """Download images for one category."""
    cat_dir = output_dir / category
    cat_dir.mkdir(parents=True, exist_ok=True)

    # Load existing progress
    progress_file = cat_dir / "_progress.json"
    if progress_file.exists():
        progress = json.loads(progress_file.read_text())
        start_page = progress.get("last_page", 0)
        downloaded = progress.get("downloaded", 0)
        local_ids = set(progress.get("ids", []))
    else:
        start_page = 0
        downloaded = 0
        local_ids = set()

    # Count existing files
    existing = len([f for f in cat_dir.iterdir()
                    if f.suffix in {".png", ".jpg", ".jpeg"} and not f.name.startswith("_")])
    if existing >= limit:
        print(f"  [{category}] Already have {existing}/{limit}, skipping")
        return existing

    tags = config["tags"]
    print(f"  [{category}] tags=\"{tags}\" | target={limit} | existing={existing}")

    page = start_page
    empty_pages = 0

    while downloaded < limit:
        posts = fetch_posts(tags, page)

        if not posts:
            empty_pages += 1
            if empty_pages > 3:
                print(f"  [{category}] No more results after page {page}")
                break
            page += 1
            time.sleep(RATE_LIMIT)
            continue

        empty_pages = 0

        for post in posts:
            if downloaded >= limit:
                break

            post_id = post.get("id")
            if not post_id or post_id in seen_ids or post_id in local_ids:
                continue

            if not is_valid_manga(post):
                continue

            file_url = post.get("file_url", "")
            if not file_url:
                continue

            ext = Path(post.get("image", "img.jpg")).suffix or ".jpg"
            local_path = cat_dir / f"{post_id}{ext}"

            if local_path.exists():
                seen_ids.add(post_id)
                local_ids.add(post_id)
                downloaded += 1
                continue

            if download_image(file_url, local_path):
                seen_ids.add(post_id)
                local_ids.add(post_id)
                downloaded += 1

                if downloaded % 50 == 0:
                    print(f"  [{category}] {downloaded}/{limit}", flush=True)
                    # Save progress
                    progress_file.write_text(json.dumps({
                        "last_page": page,
                        "downloaded": downloaded,
                        "ids": list(local_ids),
                    }))

            time.sleep(RATE_LIMIT)

        page += 1
        time.sleep(RATE_LIMIT)

    # Final progress save
    progress_file.write_text(json.dumps({
        "last_page": page,
        "downloaded": downloaded,
        "ids": list(local_ids),
    }))

    print(f"  [{category}] Done: {downloaded} images")
    return downloaded


def print_catalog(output_dir: Path):
    """Print catalog summary."""
    print("\n" + "=" * 60)
    print("CATALOG SUMMARY")
    print("=" * 60)

    total = 0
    for cat_name in sorted(CATEGORIES.keys()):
        cat_dir = output_dir / cat_name
        if cat_dir.exists():
            count = len([f for f in cat_dir.iterdir()
                        if f.suffix in {".png", ".jpg", ".jpeg"} and not f.name.startswith("_")])
        else:
            count = 0
        desc = CATEGORIES[cat_name]["desc"]
        print(f"  {cat_name:20s} {count:5d}  {desc}")
        total += 1 if count > 0 else 0

    all_images = sum(
        len([f for f in (output_dir / c).iterdir()
             if f.suffix in {".png", ".jpg", ".jpeg"} and not f.name.startswith("_")])
        for c in CATEGORIES if (output_dir / c).exists()
    )
    print(f"\n  {'TOTAL':20s} {all_images:5d} images in {total} categories")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description="Download catalogized manga from Safebooru")
    parser.add_argument("--output-dir", required=True, help="Output directory")
    parser.add_argument("--category", type=str, default=None,
                        help=f"Download only this category: {', '.join(CATEGORIES.keys())}")
    parser.add_argument("--limit", type=int, default=None,
                        help="Override per-category limit")
    parser.add_argument("--all", action="store_true",
                        help="Download all categories with default targets")
    parser.add_argument("--list", action="store_true",
                        help="List categories and exit")
    parser.add_argument("--status", action="store_true",
                        help="Show current download status")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.list:
        print("Available categories:")
        for name, cfg in CATEGORIES.items():
            print(f"  {name:20s} target={cfg['target']:5d}  {cfg['desc']}")
        total = sum(c["target"] for c in CATEGORIES.values())
        print(f"\n  Total target: {total} images")
        return

    if args.status:
        print_catalog(output_dir)
        return

    # Determine what to download
    if args.category:
        if args.category not in CATEGORIES:
            print(f"Unknown category: {args.category}", file=sys.stderr)
            print(f"Available: {', '.join(CATEGORIES.keys())}", file=sys.stderr)
            sys.exit(1)
        cats = {args.category: CATEGORIES[args.category]}
    elif args.all:
        cats = CATEGORIES
    else:
        # Default: download largest categories first
        cats = CATEGORIES

    # Global dedup across categories
    seen_ids: set[int] = set()

    # Load existing IDs from all categories
    for cat_name in CATEGORIES:
        progress_file = output_dir / cat_name / "_progress.json"
        if progress_file.exists():
            data = json.loads(progress_file.read_text())
            seen_ids.update(data.get("ids", []))

    print(f"Manga download — {len(cats)} categories, output: {output_dir}")
    print(f"Global dedup pool: {len(seen_ids)} known IDs\n")

    total_downloaded = 0
    for cat_name, cat_config in cats.items():
        limit = args.limit or cat_config["target"]
        n = download_category(cat_name, cat_config, output_dir, limit, seen_ids)
        total_downloaded += n

    print_catalog(output_dir)
    print(f"\nTotal downloaded this session: {total_downloaded}")
    print(f"\nTo create training pairs:")
    print(f"  python prepare_manga_data.py \\")
    print(f"    --source-dir {output_dir} \\")
    print(f"    --output-dir ~/datasets/manga_20k \\")
    print(f"    --pairs-per-image 5")


if __name__ == "__main__":
    main()
