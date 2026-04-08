#!/usr/bin/env python3
"""Manga dataset analysis, cataloging, and filtering."""

import argparse
import json
import math
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field, asdict
from pathlib import Path
from collections import defaultdict
from typing import Optional

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff", ".tif"}

ANOMALY_THRESHOLDS = {
    "blank": ("brightness", ">", 230),
    "black": ("brightness", "<", 20),
    "flat": ("contrast", "<", 15),
    "colored": ("saturation", ">", 30),
    "no_edges": ("edge_density", "<", 0.5),
    "blurry": ("sharpness", "<", 10),
}

QUALITY_WEIGHTS = {
    "brightness": 0.15,
    "contrast": 0.20,
    "edge_density": 0.20,
    "sharpness": 0.15,
    "binarization": 0.20,
    "saturation": 0.10,
}

DHASH_SIZE = 8
DHASH_THRESHOLD = 10

DEFAULT_WORKERS = 4
DEFAULT_SAMPLE = 500


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

@dataclass
class ImageMetrics:
    path: str
    category: str
    file_size: int
    brightness: float = 0.0
    contrast: float = 0.0
    edge_density: float = 0.0
    saturation: float = 0.0
    sharpness: float = 0.0
    binarization: float = 0.0
    dhash: int = 0
    quality_score: float = 0.0
    anomalies: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Hashing
# ---------------------------------------------------------------------------

def compute_dhash(gray: np.ndarray) -> int:
    resized = cv2.resize(gray, (DHASH_SIZE + 1, DHASH_SIZE))
    diff = resized[:, 1:] > resized[:, :-1]
    h = 0
    for bit in diff.flatten():
        h = (h << 1) | int(bit)
    return h


def hamming_distance(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


# ---------------------------------------------------------------------------
# Category detection
# ---------------------------------------------------------------------------

def detect_layout(directory: Path) -> str:
    """Return 'subdirs' if directory has subdirectories with images, else 'flat'."""
    for child in directory.iterdir():
        if child.is_dir():
            for f in child.iterdir():
                if f.suffix.lower() in IMAGE_EXTS:
                    return "subdirs"
    return "flat"


def extract_category(path: Path, layout: str) -> str:
    if layout == "subdirs":
        return path.parent.name
    name = path.stem
    # cat_4koma_2500191 -> 4koma, mega_123 -> mega
    parts = name.split("_")
    if len(parts) >= 3 and parts[0] == "cat":
        return parts[1]
    if len(parts) >= 2 and parts[-1].isdigit():
        return "_".join(parts[:-1])
    return "unknown"


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_image_metrics(path: Path, layout: str) -> ImageMetrics:
    category = extract_category(path, layout)
    fsize = path.stat().st_size
    m = ImageMetrics(path=str(path), category=category, file_size=fsize)

    img = cv2.imread(str(path))
    if img is None:
        m.anomalies.append("corrupt")
        return m

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    m.brightness = float(gray.mean())
    m.contrast = float(gray.std())

    sobel_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    sobel_mag = np.sqrt(sobel_x ** 2 + sobel_y ** 2)
    m.edge_density = float((sobel_mag > 50).mean() * 100)

    m.saturation = float(hsv[:, :, 1].mean())

    lap = cv2.Laplacian(gray, cv2.CV_32F)
    m.sharpness = float(lap.var())

    gray_u8 = gray.astype(np.uint8) if gray.dtype != np.uint8 else gray
    m.binarization = float(((gray_u8 < 30) | (gray_u8 > 225)).mean() * 100)

    m.dhash = compute_dhash(gray_u8)

    m.anomalies = detect_anomalies(m)
    m.quality_score = compute_quality_score(m)
    return m


def detect_anomalies(m: ImageMetrics) -> list[str]:
    if "corrupt" in m.anomalies:
        return ["corrupt"]
    flags = []
    for flag, (metric, op, thresh) in ANOMALY_THRESHOLDS.items():
        val = getattr(m, metric)
        if op == ">" and val > thresh:
            flags.append(flag)
        elif op == "<" and val < thresh:
            flags.append(flag)
    return flags


def compute_quality_score(m: ImageMetrics) -> float:
    if "corrupt" in m.anomalies:
        return 0.0

    def clamp01(x: float) -> float:
        return max(0.0, min(1.0, x))

    sub = {
        "brightness": clamp01(1 - abs(m.brightness - 140) / 140),
        "contrast": clamp01(m.contrast / 70),
        "edge_density": clamp01(m.edge_density / 5),
        "sharpness": clamp01(math.log(m.sharpness + 1) / 8),
        "binarization": clamp01(m.binarization / 80),
        "saturation": clamp01(1 - m.saturation / 50),
    }
    score = sum(QUALITY_WEIGHTS[k] * sub[k] for k in QUALITY_WEIGHTS)
    return round(score * 10, 2)


# ---------------------------------------------------------------------------
# Duplicates
# ---------------------------------------------------------------------------

def find_duplicates(metrics: list[ImageMetrics]) -> list[list[int]]:
    """Return groups of duplicate indices (Hamming distance <= threshold)."""
    n = len(metrics)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    # Build hash buckets — only compare within same bucket ± 1 bit flip
    # For large datasets, exact O(n^2) is too slow; use bucket approach
    buckets: dict[int, list[int]] = defaultdict(list)
    for i, m in enumerate(metrics):
        if "corrupt" not in m.anomalies:
            buckets[m.dhash].append(i)

    # Exact matches first
    for indices in buckets.values():
        if len(indices) > 1:
            for idx in indices[1:]:
                union(indices[0], idx)

    # For near-duplicates with threshold > 0, sample-based approach
    if DHASH_THRESHOLD > 0 and n <= 50000:
        hashes = [(m.dhash, i) for i, m in enumerate(metrics) if "corrupt" not in m.anomalies]
        hashes.sort(key=lambda x: x[0])
        # Compare neighbors in sorted order — catches many near-dupes
        for j in range(len(hashes) - 1):
            h1, i1 = hashes[j]
            for k in range(j + 1, min(j + 50, len(hashes))):
                h2, i2 = hashes[k]
                if hamming_distance(h1, h2) <= DHASH_THRESHOLD:
                    union(i1, i2)

    groups: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        r = find(i)
        groups[r].append(i)

    return [g for g in groups.values() if len(g) > 1]


# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------

def collect_image_paths(directory: Path) -> list[Path]:
    return sorted(p for p in directory.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def sample_paths(paths: list[Path], n: int, layout: str) -> list[Path]:
    """Stratified sampling by category."""
    if n >= len(paths):
        return paths

    by_cat: dict[str, list[Path]] = defaultdict(list)
    for p in paths:
        by_cat[extract_category(p, layout)].append(p)

    rng = np.random.default_rng(42)
    sampled: list[Path] = []
    total = len(paths)
    for cat, cat_paths in by_cat.items():
        k = max(1, round(n * len(cat_paths) / total))
        k = min(k, len(cat_paths))
        chosen = rng.choice(len(cat_paths), size=k, replace=False)
        sampled.extend(cat_paths[i] for i in chosen)

    return sampled[:n]


# ---------------------------------------------------------------------------
# Parallel processing
# ---------------------------------------------------------------------------

def process_all(paths: list[Path], layout: str, workers: int, label: str = "Processing") -> list[ImageMetrics]:
    results: list[ImageMetrics] = []
    total = len(paths)
    done = 0

    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(compute_image_metrics, p, layout): p for p in paths}
        for future in as_completed(futures):
            done += 1
            if done % 200 == 0 or done == total:
                print(f"\r  {label}: {done}/{total}", end="", flush=True)
            try:
                results.append(future.result())
            except Exception as e:
                p = futures[future]
                results.append(ImageMetrics(
                    path=str(p), category=extract_category(p, layout),
                    file_size=0, anomalies=["corrupt"],
                ))
    print()
    return results


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def print_report(metrics: list[ImageMetrics], directory: Path, duplicates: list[list[int]]):
    total = len(metrics)
    total_size = sum(m.file_size for m in metrics)

    print(f"\n=== Manga Dataset Analysis ===")
    print(f"Directory: {directory}/")
    print(f"Total: {total} images ({format_size(total_size)})")

    # Per-category stats
    by_cat: dict[str, list[ImageMetrics]] = defaultdict(list)
    for m in metrics:
        by_cat[m.category].append(m)

    print(f"\n--- Per-category ---")
    for cat in sorted(by_cat, key=lambda c: -len(by_cat[c])):
        ms = by_cat[cat]
        n = len(ms)
        pct = n / total * 100
        br = np.array([m.brightness for m in ms])
        ctr = np.array([m.contrast for m in ms])
        bn = np.array([m.binarization for m in ms])
        qs = np.array([m.quality_score for m in ms])
        print(f"  {cat:<20s} {n:>5d} ({pct:4.1f}%)  "
              f"br={br.mean():.0f}\u00b1{br.std():.0f}  "
              f"ctr={ctr.mean():.0f}\u00b1{ctr.std():.0f}  "
              f"bin={bn.mean():.0f}%  "
              f"q={qs.mean():.1f}\u00b1{qs.std():.1f}")

    # Anomalies
    anomaly_counts: dict[str, int] = defaultdict(int)
    flagged = set()
    for i, m in enumerate(metrics):
        for a in m.anomalies:
            anomaly_counts[a] += 1
            flagged.add(i)

    dup_images = sum(len(g) - 1 for g in duplicates)
    if duplicates:
        flagged.update(i for g in duplicates for i in g[1:])

    print(f"\n--- Anomalies ---")
    for flag in ["blank", "black", "flat", "colored", "no_edges", "blurry", "corrupt"]:
        if anomaly_counts[flag]:
            print(f"  {flag:<16s} {anomaly_counts[flag]:>5d} ({anomaly_counts[flag]/total*100:.1f}%)")
    if duplicates:
        print(f"  {'duplicates':<16s} {len(duplicates)} groups ({dup_images} images)")
    print(f"  Total flagged:   {len(flagged):>5d} ({len(flagged)/total*100:.1f}%)")

    # Quality distribution
    scores = [m.quality_score for m in metrics]
    bins = [(0, 2, "bad"), (2, 5, "ok"), (5, 8, "good"), (8, 10.01, "great")]
    print(f"\n--- Quality distribution ---")
    for lo, hi, label in bins:
        count = sum(1 for s in scores if lo <= s < hi)
        print(f"  {lo:.0f}-{hi:.0f} ({label:<5s}): {count:>5d} ({count/total*100:.1f}%)")


def format_size(nbytes: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if nbytes < 1024:
            return f"{nbytes:.1f} {unit}"
        nbytes /= 1024
    return f"{nbytes:.1f} TB"


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------

def cmd_stats(args):
    directory = Path(args.directory)
    paths = collect_image_paths(directory)
    if not paths:
        print(f"No images found in {directory}")
        return

    layout = detect_layout(directory)
    sample = sample_paths(paths, args.sample, layout)
    print(f"Sampling {len(sample)}/{len(paths)} images (stratified)...")
    metrics = process_all(sample, layout, args.workers, "Sampling")
    duplicates = find_duplicates(metrics) if len(metrics) <= 2000 else []
    print_report(metrics, directory, duplicates)


def cmd_analyze(args):
    directory = Path(args.directory)
    paths = collect_image_paths(directory)
    if not paths:
        print(f"No images found in {directory}")
        return

    layout = detect_layout(directory)
    print(f"Analyzing {len(paths)} images ({layout} layout)...")
    metrics = process_all(paths, layout, args.workers, "Analyzing")
    duplicates = find_duplicates(metrics)

    # Mark duplicate anomalies
    for group in duplicates:
        scores = [(metrics[i].quality_score, i) for i in group]
        scores.sort(reverse=True)
        for _, idx in scores[1:]:
            if "duplicate" not in metrics[idx].anomalies:
                metrics[idx].anomalies.append("duplicate")

    print_report(metrics, directory, duplicates)

    if args.json:
        export = {
            "directory": str(directory),
            "total": len(metrics),
            "metrics": [asdict(m) for m in metrics],
            "duplicates": [[metrics[i].path for i in g] for g in duplicates],
        }
        Path(args.json).write_text(json.dumps(export, indent=2))
        print(f"\nJSON report saved to {args.json}")


def cmd_filter(args):
    directory = Path(args.directory)
    paths = collect_image_paths(directory)
    if not paths:
        print(f"No images found in {directory}")
        return

    layout = detect_layout(directory)
    print(f"Analyzing {len(paths)} images for filtering...")
    metrics = process_all(paths, layout, args.workers, "Analyzing")

    quarantine = directory.parent / f"{directory.name}_quarantine"
    to_move: list[tuple[Path, str]] = []

    # Flag anomalies
    for m in metrics:
        for a in m.anomalies:
            to_move.append((Path(m.path), a))

    # Flag duplicates
    if not args.keep_duplicates:
        duplicates = find_duplicates(metrics)
        for group in duplicates:
            scores = [(metrics[i].quality_score, i) for i in group]
            scores.sort(reverse=True)
            for _, idx in scores[1:]:
                to_move.append((Path(metrics[idx].path), "duplicate"))

    # Deduplicate moves (keep first reason)
    seen: set[str] = set()
    unique_moves: list[tuple[Path, str]] = []
    for path, reason in to_move:
        key = str(path)
        if key not in seen:
            seen.add(key)
            unique_moves.append((path, reason))

    if not unique_moves:
        print("Nothing to filter.")
        return

    print(f"\nWill move {len(unique_moves)} images to {quarantine}/")
    by_reason: dict[str, int] = defaultdict(int)
    for _, reason in unique_moves:
        by_reason[reason] += 1
    for reason, count in sorted(by_reason.items(), key=lambda x: -x[1]):
        print(f"  {reason}: {count}")

    if args.dry_run:
        print("\n[dry-run] No files moved.")
        return

    moved = 0
    for path, reason in unique_moves:
        dest_dir = quarantine / reason
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / path.name
        if dest.exists():
            dest = dest_dir / f"{path.stem}_{hash(str(path)) & 0xFFFF:04x}{path.suffix}"
        shutil.move(str(path), str(dest))
        moved += 1

    print(f"\nMoved {moved} images to {quarantine}/")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Manga dataset analysis and filtering")
    parser.add_argument("-w", "--workers", type=int, default=DEFAULT_WORKERS)
    sub = parser.add_subparsers(dest="command", required=True)

    p_stats = sub.add_parser("stats", help="Quick summary (sampled)")
    p_stats.add_argument("directory")
    p_stats.add_argument("-n", "--sample", type=int, default=DEFAULT_SAMPLE)

    p_analyze = sub.add_parser("analyze", help="Full analysis")
    p_analyze.add_argument("directory")
    p_analyze.add_argument("--json", type=str, default=None, help="Save JSON report")

    p_filter = sub.add_parser("filter", help="Move anomalies to quarantine")
    p_filter.add_argument("directory")
    p_filter.add_argument("--dry-run", action="store_true")
    p_filter.add_argument("--keep-duplicates", action="store_true")

    args = parser.parse_args()
    {"stats": cmd_stats, "analyze": cmd_analyze, "filter": cmd_filter}[args.command](args)


if __name__ == "__main__":
    main()
