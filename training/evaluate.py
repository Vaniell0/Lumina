"""Unified evaluation CLI for MangaNet models.

Usage:
    # Evaluate a single checkpoint:
    python evaluate.py --checkpoint models/manga_v3.pt --model-type manga-v3 \
        --data-dir data/manga --limit 200 --output eval_v3.json

    # Compare two evaluation JSONs:
    python evaluate.py --compare eval_v2.json eval_v3.json

    # Rank all checkpoints in a directory:
    python evaluate.py --rank-checkpoints checkpoints_v3/ \
        --data-dir data/manga_test --metric composite_v3

    # Prepare fixed test set (50 pairs):
    python evaluate.py --prepare-test --data-dir data/manga --n 50
"""

import argparse
import json
import random
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from dataset import MangaDataset
from model import MangaNet, MangaNetV2, MangaNetV3, count_params
from metrics import (
    MangaMetrics, DecomposedMetrics,
    compute_metrics, compute_decomposed_metrics, composite_score_v3,
    format_metrics_row, format_decomposed_row,
)


def load_model(checkpoint: str, model_type: str, device: torch.device):
    """Load model from checkpoint with correct architecture."""
    if model_type == "manga-v3":
        model = MangaNetV3()
    elif model_type == "manga-v2":
        model = MangaNetV2()
    elif model_type == "manga":
        model = MangaNet(out_channels=3)
    else:
        raise ValueError(f"Unknown model type: {model_type}")

    state = torch.load(checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(state, strict=False)
    model.to(device).eval()
    return model


def has_decomposed_head(model_type: str) -> bool:
    return model_type in ("manga-v2", "manga-v3")


def evaluate_checkpoint(
    checkpoint: str,
    model_type: str,
    data_dir: str,
    limit: int = 0,
    device: torch.device | None = None,
    save_samples: int = 5,
    output_dir: Path | None = None,
) -> dict:
    """Evaluate a checkpoint on a dataset. Returns metrics dict."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = load_model(checkpoint, model_type, device)
    print(f"Model: {model_type}, params: {count_params(model):,}")

    dataset = MangaDataset(data_dir, size=256, augment=False)
    if limit > 0 and limit < len(dataset):
        rng = random.Random(42)
        indices = sorted(rng.sample(range(len(dataset)), limit))
        dataset = Subset(dataset, indices)

    loader = DataLoader(dataset, batch_size=8, shuffle=False,
                        num_workers=2, pin_memory=True)

    decomposed = has_decomposed_head(model_type)
    all_preds, all_targets = [], []
    all_lines, all_tones = [], []
    sample_data = []

    t0 = time.time()
    with torch.no_grad():
        for batch_idx, (inputs, targets, _edges) in enumerate(loader):
            inputs = inputs.to(device)

            if decomposed:
                output, line_mask, tone_map = model(inputs)
                all_lines.append(line_mask.float().cpu())
                all_tones.append(tone_map.float().cpu())
            else:
                output = model(inputs)

            all_preds.append(output.float().cpu())
            all_targets.append(targets)

            # Collect samples from first batch
            if batch_idx == 0 and save_samples > 0:
                n = min(save_samples, inputs.size(0))
                for i in range(n):
                    entry = {
                        "input": inputs[i].cpu(),
                        "output": output[i].float().cpu(),
                        "target": targets[i],
                    }
                    if decomposed:
                        entry["line"] = line_mask[i].float().cpu()
                        entry["tone"] = tone_map[i].float().cpu()
                    sample_data.append(entry)

    elapsed = time.time() - t0
    preds_cat = torch.cat(all_preds)
    tgts_cat = torch.cat(all_targets)

    base_m = compute_metrics(preds_cat, tgts_cat)
    result = {
        "checkpoint": str(checkpoint),
        "model_type": model_type,
        "n_samples": len(preds_cat),
        "eval_time_s": elapsed,
        "base": base_m.to_dict(),
    }

    if decomposed:
        lines_cat = torch.cat(all_lines)
        tones_cat = torch.cat(all_tones)
        decomp_m = compute_decomposed_metrics(lines_cat, tones_cat, tgts_cat, model)
        v3_comp = composite_score_v3(base_m, decomp_m)
        result["decomposed"] = decomp_m.to_dict()
        result["composite_v3"] = v3_comp
    else:
        result["composite_v3"] = base_m.composite_score

    # Save sample images
    if output_dir and sample_data:
        output_dir.mkdir(parents=True, exist_ok=True)
        _save_sample_grid(sample_data, output_dir / "samples.png", decomposed)

    return result


def _save_sample_grid(samples: list[dict], path: Path, decomposed: bool):
    """Save grid: input | output | target [| line | tone]."""
    rows = []
    for s in samples:
        inp = (s["input"].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        out = (s["output"].clamp(0, 1).permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        tgt = (s["target"].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        panels = [inp, out, tgt]

        if decomposed and "line" in s:
            line = (s["line"][0].clamp(0, 1).numpy() * 255).astype(np.uint8)
            line = np.stack([line] * 3, axis=-1)
            tone = (s["tone"][0].clamp(0, 1).numpy() * 255).astype(np.uint8)
            tone = np.stack([tone] * 3, axis=-1)
            panels.extend([line, tone])

        rows.append(np.concatenate(panels, axis=1))

    grid = np.concatenate(rows, axis=0)
    grid_bgr = cv2.cvtColor(grid, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(path), grid_bgr)
    print(f"Samples saved: {path}")


def compare_evals(paths: list[str]):
    """Compare two or more evaluation JSON files side-by-side."""
    evals = []
    for p in paths:
        with open(p) as f:
            evals.append((Path(p).stem, json.load(f)))

    # Header
    names = [name for name, _ in evals]
    print(f"\n{'Metric':<25s}", end="")
    for n in names:
        print(f"  {n:>14s}", end="")
    if len(names) == 2:
        print(f"  {'delta':>10s}", end="")
    print()
    print("-" * (25 + 16 * len(names) + (12 if len(names) == 2 else 0)))

    # Base metrics
    base_keys = [
        "composite_score", "ssim", "psnr", "edge_f1", "edge_precision", "edge_recall",
        "ink_coverage_error", "laplacian_var", "hf_energy_ratio", "contrast_ratio",
    ]
    for key in base_keys:
        print(f"{key:<25s}", end="")
        vals = []
        for _, ev in evals:
            v = ev.get("base", {}).get(key, 0)
            vals.append(v)
            print(f"  {v:>14.4f}", end="")
        if len(vals) == 2:
            d = vals[1] - vals[0]
            sign = "+" if d >= 0 else ""
            print(f"  {sign}{d:>9.4f}", end="")
        print()

    # Composite V3 if available
    has_v3 = any("composite_v3" in ev for _, ev in evals)
    if has_v3:
        print(f"{'composite_v3':<25s}", end="")
        vals = []
        for _, ev in evals:
            v = ev.get("composite_v3", 0)
            vals.append(v)
            print(f"  {v:>14.4f}", end="")
        if len(vals) == 2:
            d = vals[1] - vals[0]
            sign = "+" if d >= 0 else ""
            print(f"  {sign}{d:>9.4f}", end="")
        print()

    # Decomposed metrics if available
    decomp_keys = [
        "line_binarization", "line_f1", "line_precision", "line_recall",
        "tone_purity", "tone_smoothness", "soft_threshold_temp",
    ]
    has_decomp = any("decomposed" in ev for _, ev in evals)
    if has_decomp:
        print(f"\n{'--- Decomposed ---':<25s}")
        for key in decomp_keys:
            print(f"{key:<25s}", end="")
            vals = []
            for _, ev in evals:
                v = ev.get("decomposed", {}).get(key, 0)
                vals.append(v)
                print(f"  {v:>14.4f}", end="")
            if len(vals) == 2:
                d = vals[1] - vals[0]
                sign = "+" if d >= 0 else ""
                print(f"  {sign}{d:>9.4f}", end="")
            print()

    print()


def rank_checkpoints(
    checkpoints_dir: str,
    data_dir: str,
    model_type: str = "manga-v3",
    metric: str = "composite_v3",
    limit: int = 50,
):
    """Evaluate and rank all checkpoints in a directory."""
    cp_dir = Path(checkpoints_dir)

    # Try pre-computed metrics first
    metric_files = sorted(cp_dir.glob("epoch_*_metrics.json"))
    if metric_files:
        print(f"Found {len(metric_files)} pre-computed metrics files")
        results = []
        for mf in metric_files:
            with open(mf) as f:
                data = json.load(f)
            epoch = data.get("epoch", 0)

            # Extract the requested metric
            if metric == "composite_v3":
                score = data.get("composite_v3", 0)
            elif metric in data.get("base", {}):
                score = data["base"][metric]
            elif metric in data.get("decomposed", {}):
                score = data["decomposed"][metric]
            else:
                score = data.get(metric, 0)

            results.append((epoch, score, data))

        # Sort by metric (higher is better except for certain metrics)
        lower_is_better = metric in ("tone_smoothness", "ink_coverage_error", "mae", "val_loss")
        results.sort(key=lambda x: x[1], reverse=not lower_is_better)

        print(f"\nRanking by: {metric} ({'lower' if lower_is_better else 'higher'} is better)")
        print(f"{'Rank':<6s} {'Epoch':<8s} {metric:<20s} {'val_loss':<12s} {'comp_v3':<12s}")
        print("-" * 60)
        for rank, (ep, score, data) in enumerate(results, 1):
            vl = data.get("val_loss", 0)
            cv3 = data.get("composite_v3", 0)
            marker = " <-- BEST" if rank == 1 else ""
            print(f"{rank:<6d} {ep:<8d} {score:<20.6f} {vl:<12.6f} {cv3:<12.4f}{marker}")

        print(f"\nBest: epoch {results[0][0]} ({metric}={results[0][1]:.6f})")
        return

    # No pre-computed: evaluate each checkpoint
    cp_files = sorted(cp_dir.glob("epoch_*.pt"))
    if not cp_files:
        print(f"No checkpoints found in {cp_dir}")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Evaluating {len(cp_files)} checkpoints on {data_dir} (limit={limit})...")

    results = []
    for cp in cp_files:
        epoch_str = cp.stem.replace("epoch_", "")
        try:
            epoch_num = int(epoch_str)
        except ValueError:
            continue

        res = evaluate_checkpoint(str(cp), model_type, data_dir,
                                  limit=limit, device=device, save_samples=0)
        score = res.get(metric, res.get("base", {}).get(metric, 0))
        results.append((epoch_num, score, res))
        print(f"  epoch {epoch_num:3d}: {metric}={score:.6f}")

    lower_is_better = metric in ("tone_smoothness", "ink_coverage_error", "mae")
    results.sort(key=lambda x: x[1], reverse=not lower_is_better)

    print(f"\n--- Ranking by {metric} ---")
    for rank, (ep, score, _) in enumerate(results[:20], 1):
        print(f"  #{rank}: epoch {ep:3d} → {metric}={score:.6f}")

    print(f"\nBest: epoch {results[0][0]} ({metric}={results[0][1]:.6f})")


def prepare_test_set(data_dir: str, n: int = 50, seed: int = 42):
    """Copy N random pairs to data/manga_test/ as a fixed test set."""
    src = Path(data_dir)
    dst = src.parent / "manga_test"
    inputs_src = src / "inputs"
    manga_src = src / "manga"

    if not inputs_src.exists() or not manga_src.exists():
        print(f"ERROR: {src} must contain inputs/ and manga/ subdirectories")
        return

    # Collect valid pairs
    pairs = []
    for manga_path in sorted(manga_src.glob("*.png")):
        input_path = inputs_src / manga_path.name
        if input_path.exists():
            pairs.append(manga_path.name)

    if not pairs:
        # Try .jpg
        for manga_path in sorted(manga_src.glob("*.jpg")):
            input_path = inputs_src / manga_path.name
            if input_path.exists():
                pairs.append(manga_path.name)

    print(f"Total pairs: {len(pairs)}")

    rng = random.Random(seed)
    n = min(n, len(pairs))
    selected = rng.sample(pairs, n)

    dst_inputs = dst / "inputs"
    dst_manga = dst / "manga"
    dst_inputs.mkdir(parents=True, exist_ok=True)
    dst_manga.mkdir(parents=True, exist_ok=True)

    for name in selected:
        shutil.copy2(inputs_src / name, dst_inputs / name)
        shutil.copy2(manga_src / name, dst_manga / name)

    print(f"Test set: {n} pairs → {dst}")
    # Save manifest
    manifest = dst / "manifest.json"
    with open(manifest, "w") as f:
        json.dump({"seed": seed, "n": n, "files": sorted(selected)}, f, indent=2)
    print(f"Manifest: {manifest}")


def main():
    parser = argparse.ArgumentParser(description="MangaNet evaluation toolkit")

    # Modes (mutually exclusive)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--checkpoint", help="Evaluate a single checkpoint")
    group.add_argument("--compare", nargs="+", metavar="JSON",
                       help="Compare evaluation JSONs side-by-side")
    group.add_argument("--rank-checkpoints", metavar="DIR",
                       help="Rank all checkpoints in directory")
    group.add_argument("--prepare-test", action="store_true",
                       help="Prepare fixed test set")

    # Common options
    parser.add_argument("--data-dir", help="Dataset directory (inputs/ + manga/)")
    parser.add_argument("--model-type",
                        choices=["manga", "manga-v2", "manga-v3"],
                        default="manga-v3")
    parser.add_argument("--limit", type=int, default=0,
                        help="Limit evaluation to N samples (0=all)")
    parser.add_argument("--output", help="Output JSON path for --checkpoint mode")
    parser.add_argument("--metric", default="composite_v3",
                        help="Metric for --rank-checkpoints (default: composite_v3)")
    parser.add_argument("--n", type=int, default=50,
                        help="Number of pairs for --prepare-test (default: 50)")

    args = parser.parse_args()

    if args.compare:
        compare_evals(args.compare)
        return

    if args.prepare_test:
        if not args.data_dir:
            parser.error("--data-dir is required for --prepare-test")
        prepare_test_set(args.data_dir, n=args.n)
        return

    if args.rank_checkpoints:
        if not args.data_dir:
            parser.error("--data-dir is required for --rank-checkpoints")
        rank_checkpoints(args.rank_checkpoints, args.data_dir,
                         model_type=args.model_type, metric=args.metric,
                         limit=args.limit or 50)
        return

    if args.checkpoint:
        if not args.data_dir:
            parser.error("--data-dir is required for --checkpoint")

        output_path = args.output or f"eval_{Path(args.checkpoint).stem}.json"
        output_dir = Path(output_path).parent / f"eval_{Path(args.checkpoint).stem}"

        result = evaluate_checkpoint(
            args.checkpoint, args.model_type, args.data_dir,
            limit=args.limit, save_samples=5, output_dir=output_dir,
        )

        with open(output_path, "w") as f:
            json.dump(result, f, indent=2, default=lambda x: float(x))
        print(f"\nResults saved: {output_path}")

        # Print summary
        base = result["base"]
        print(f"\n--- Summary ---")
        print(f"Samples: {result['n_samples']}, Time: {result['eval_time_s']:.1f}s")
        print(f"SSIM: {base['ssim']:.4f}  Edge F1: {base['edge_f1']:.4f}  "
              f"Composite: {base['composite_score']:.4f}")
        if "decomposed" in result:
            d = result["decomposed"]
            print(f"Line bin: {d['line_binarization']:.3f}  Line F1: {d['line_f1']:.4f}  "
                  f"Tone pur: {d['tone_purity']:.4f}  Tone sm: {d['tone_smoothness']:.5f}")
            print(f"Composite V3: {result['composite_v3']:.4f}")


if __name__ == "__main__":
    main()
