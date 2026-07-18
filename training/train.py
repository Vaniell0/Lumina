"""
Training script for Lumina style models.

Usage:
    python train.py \
        --data-dir ~/datasets/lumina/ \
        --style ascii \
        --epochs 50 \
        --batch-size 16 \
        --lr 1e-3 \
        --output models/ascii.pt
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.amp import autocast, GradScaler
from torch.utils.data import DataLoader, random_split

from dataset import LuminaDataset, CharGridDataset, PixelArtDataset, MangaDataset


def _safe_save(state_dict, path):
    """torch.save with automatic parent directory creation."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(state_dict, path)
from model import (DSUNetSE, CharGridNet, PixelArtNet,
                   MangaNetV3, MangaNetV4, MangaNetV5, MangaNetV6,
                   MangaNetV7, MangaNetV7Mini,
                   VJepaDistiller, VJepaAdapter, count_params)
from losses import sobel_edges_batch as _sobel_edges_batch
from losses import weighted_l1 as _weighted_l1
from losses import binarization_loss as _binarization_loss
from losses import saturation_loss as _saturation_loss
from losses import focal_frequency_loss as _focal_frequency_loss
from losses import line_supervision_loss as _line_supervision_loss
from losses import tone_smoothness_loss as _tone_smoothness_loss
from losses import white_area_loss as _white_area_loss
from losses import bimodal_loss as _bimodal_loss
from losses import line_sharpness_loss as _line_sharpness_loss
from losses import tone_flatness_loss as _tone_flatness_loss
from losses import feature_distill_loss as _feature_distill_loss


def train_style(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Dataset
    dataset = LuminaDataset(args.data_dir, args.style, size=128)
    print(f"Dataset: {len(dataset)} samples")

    # Split: 90% train, 10% val
    n_val = max(1, len(dataset) // 10)
    n_train = len(dataset) - n_val
    train_set, val_set = random_split(dataset, [n_train, n_val])

    train_loader = DataLoader(train_set, batch_size=args.batch_size,
                              shuffle=True, num_workers=min(2, os.cpu_count() or 1),
                            pin_memory=True, persistent_workers=True)
    val_loader = DataLoader(val_set, batch_size=args.batch_size,
                            num_workers=min(2, os.cpu_count() or 1),
                            pin_memory=True, persistent_workers=True)

    # Model
    model = DSUNetSE(out_channels=3).to(device)
    print(f"Model params: {count_params(model):,}")

    # Loss & optimizer
    criterion = nn.L1Loss() if args.loss == "l1" else nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs
    )

    best_val_loss = float("inf")

    for epoch in range(args.epochs):
        # Train
        model.train()
        train_loss = 0.0
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)

            outputs = model(inputs)
            loss = criterion(outputs, targets)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * inputs.size(0)

        train_loss /= n_train
        scheduler.step()

        # Validate
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                val_loss += loss.item() * inputs.size(0)

        val_loss /= n_val

        lr = optimizer.param_groups[0]["lr"]
        print(f"Epoch {epoch+1:3d}/{args.epochs}  "
              f"train_loss={train_loss:.6f}  val_loss={val_loss:.6f}  lr={lr:.2e}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            _safe_save(model.state_dict(), args.output)
            print(f"  → Saved best model (val_loss={val_loss:.6f})")

    print(f"\nTraining complete. Best val_loss: {best_val_loss:.6f}")
    print(f"Model saved to: {args.output}")


def train_chargrid(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Two datasets: augmented for train, clean for val
    full_dataset = CharGridDataset(args.data_dir, size=args.size, augment=False)
    n_val = max(1, len(full_dataset) // 10)
    n_train = len(full_dataset) - n_val

    train_indices, val_indices = random_split(range(len(full_dataset)), [n_train, n_val])

    train_dataset = CharGridDataset(args.data_dir, size=args.size, augment=True)
    val_dataset = CharGridDataset(args.data_dir, size=args.size, augment=False)

    from torch.utils.data import Subset
    train_set = Subset(train_dataset, train_indices.indices)
    val_set = Subset(val_dataset, val_indices.indices)

    print(f"Dataset: {len(full_dataset)} samples, input size: {args.size}x{args.size}")
    print(f"Train: {n_train} (augmented), Val: {n_val}")

    train_loader = DataLoader(train_set, batch_size=args.batch_size,
                              shuffle=True, num_workers=min(2, os.cpu_count() or 1),
                            pin_memory=True, persistent_workers=True)
    val_loader = DataLoader(val_set, batch_size=args.batch_size,
                            num_workers=min(2, os.cpu_count() or 1),
                            pin_memory=True, persistent_workers=True)

    model = CharGridNet().to(device)
    if args.resume:
        state = torch.load(args.resume, map_location=device, weights_only=True)
        # Partial load: allow missing keys (e.g. orient_head added in v6)
        missing, unexpected = model.load_state_dict(state, strict=False)
        print(f"Resumed from: {args.resume}")
        if missing:
            print(f"  New layers (random init): {missing}")
    print(f"Model params: {count_params(model):,}")

    # Compute class weights from a sample of the dataset to fix glyph collapse
    print("Computing class weights...")
    from model import N_GLYPHS
    class_counts = torch.zeros(N_GLYPHS)
    n_sample = min(200, len(full_dataset))
    for i in range(n_sample):
        _, glyphs, _, _ = full_dataset[i]
        for c in range(N_GLYPHS):
            class_counts[c] += (glyphs == c).sum().item()
    # Inverse frequency weights, clamped to [0.5, 5.0]
    class_counts = class_counts.clamp(min=1)
    weights = class_counts.sum() / (N_GLYPHS * class_counts)
    weights = weights.clamp(0.5, 5.0).to(device)
    print(f"Class weights range: [{weights.min():.2f}, {weights.max():.2f}]")

    ce_loss = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.1)
    l1_loss = nn.L1Loss()
    orient_loss = nn.SmoothL1Loss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=50, T_mult=2  # restart at 50, 150, 350...
    )

    best_val_loss = float("inf")
    patience = 40
    stale = 0

    for epoch in range(args.epochs):
        model.train()
        train_total = 0.0
        for inputs, glyph_targets, color_targets, orient_targets in train_loader:
            inputs = inputs.to(device)
            glyph_targets = glyph_targets.to(device)
            color_targets = color_targets.to(device)
            orient_targets = orient_targets.to(device)

            glyph_logits, colors, orient = model(inputs)

            loss_g = ce_loss(glyph_logits, glyph_targets)
            loss_c = l1_loss(colors, color_targets)
            loss_o = orient_loss(orient, orient_targets)
            loss = loss_g + loss_c + 0.5 * loss_o

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_total += loss.item() * inputs.size(0)

        train_total /= n_train
        scheduler.step()

        model.eval()
        val_total = 0.0
        with torch.no_grad():
            for inputs, glyph_targets, color_targets, orient_targets in val_loader:
                inputs = inputs.to(device)
                glyph_targets = glyph_targets.to(device)
                color_targets = color_targets.to(device)
                orient_targets = orient_targets.to(device)

                glyph_logits, colors, orient = model(inputs)
                loss_g = ce_loss(glyph_logits, glyph_targets)
                loss_c = l1_loss(colors, color_targets)
                loss_o = orient_loss(orient, orient_targets)
                val_total += (loss_g.item() + loss_c.item() + 0.5 * loss_o.item()) * inputs.size(0)

        val_total /= n_val

        lr = optimizer.param_groups[0]["lr"]
        print(f"Epoch {epoch+1:3d}/{args.epochs}  "
              f"train_loss={train_total:.6f}  val_loss={val_total:.6f}  lr={lr:.2e}")

        if val_total < best_val_loss:
            best_val_loss = val_total
            stale = 0
            _safe_save(model.state_dict(), args.output)
            print(f"  -> Saved best model (val_loss={val_total:.6f})")
        else:
            stale += 1
            if stale >= patience:
                print(f"  Early stopping: no improvement for {patience} epochs")
                break

    print(f"\nTraining complete. Best val_loss: {best_val_loss:.6f}")
    print(f"Model saved to: {args.output}")


def train_pixelart(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    full_dataset = PixelArtDataset(args.data_dir, size=args.size)
    n_val = max(1, len(full_dataset) // 10)
    n_train = len(full_dataset) - n_val

    train_indices, val_indices = random_split(range(len(full_dataset)), [n_train, n_val])

    train_dataset = PixelArtDataset(args.data_dir, size=args.size, augment=True)
    val_dataset = PixelArtDataset(args.data_dir, size=args.size)

    from torch.utils.data import Subset
    train_set = Subset(train_dataset, train_indices.indices)
    val_set = Subset(val_dataset, val_indices.indices)

    print(f"Dataset: {len(full_dataset)} samples, input size: {args.size}x{args.size}")
    print(f"Train: {n_train} (augmented), Val: {n_val}")

    train_loader = DataLoader(train_set, batch_size=args.batch_size,
                              shuffle=True, num_workers=min(2, os.cpu_count() or 1),
                            pin_memory=True, persistent_workers=True)
    val_loader = DataLoader(val_set, batch_size=args.batch_size,
                            num_workers=min(2, os.cpu_count() or 1),
                            pin_memory=True, persistent_workers=True)

    model = PixelArtNet().to(device)
    if args.resume:
        state = torch.load(args.resume, map_location=device, weights_only=True)
        missing, unexpected = model.load_state_dict(state, strict=False)
        print(f"Resumed from: {args.resume}")
        if missing:
            print(f"  New layers (random init): {missing}")
    print(f"Model params: {count_params(model):,}")

    l1_loss = nn.L1Loss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=50, T_mult=2
    )

    best_val_loss = float("inf")
    patience = 40
    stale = 0

    for epoch in range(args.epochs):
        model.train()
        train_total = 0.0
        for inputs, cf_tgt, cm_tgt, cc_tgt, det_tgt in train_loader:
            inputs = inputs.to(device)
            cf_tgt = cf_tgt.to(device)
            cm_tgt = cm_tgt.to(device)
            cc_tgt = cc_tgt.to(device)
            det_tgt = det_tgt.to(device)

            out = model(inputs)

            loss_cf = l1_loss(out["color_fine"], cf_tgt)
            loss_cm = l1_loss(out["color_mid"], cm_tgt)
            loss_cc = l1_loss(out["color_coarse"], cc_tgt)
            loss_det = l1_loss(out["detail"], det_tgt)
            loss = loss_cf + loss_cm + loss_cc + 2.0 * loss_det

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_total += loss.item() * inputs.size(0)

        train_total /= n_train
        scheduler.step()

        model.eval()
        val_total = 0.0
        with torch.no_grad():
            for inputs, cf_tgt, cm_tgt, cc_tgt, det_tgt in val_loader:
                inputs = inputs.to(device)
                cf_tgt = cf_tgt.to(device)
                cm_tgt = cm_tgt.to(device)
                cc_tgt = cc_tgt.to(device)
                det_tgt = det_tgt.to(device)

                out = model(inputs)
                loss_cf = l1_loss(out["color_fine"], cf_tgt)
                loss_cm = l1_loss(out["color_mid"], cm_tgt)
                loss_cc = l1_loss(out["color_coarse"], cc_tgt)
                loss_det = l1_loss(out["detail"], det_tgt)
                val_total += (loss_cf.item() + loss_cm.item() + loss_cc.item()
                              + 2.0 * loss_det.item()) * inputs.size(0)

        val_total /= n_val

        lr = optimizer.param_groups[0]["lr"]
        print(f"Epoch {epoch+1:3d}/{args.epochs}  "
              f"train_loss={train_total:.6f}  val_loss={val_total:.6f}  lr={lr:.2e}")

        if val_total < best_val_loss:
            best_val_loss = val_total
            stale = 0
            _safe_save(model.state_dict(), args.output)
            print(f"  -> Saved best model (val_loss={val_total:.6f})")
        else:
            stale += 1
            if stale >= patience:
                print(f"  Early stopping: no improvement for {patience} epochs")
                break

    print(f"\nTraining complete. Best val_loss: {best_val_loss:.6f}")
    print(f"Model saved to: {args.output}")


def train_manga_v3(args):
    """Train MangaNetV3: wider + dilated RF + Sobel input + SE encoder.

    Every epoch: saves checkpoint, computes metrics JSON, saves sample image.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    import json
    from tqdm import tqdm
    import random as _rnd
    from torch.utils.data import Subset
    from metrics import compute_metrics, compute_decomposed_metrics, composite_score_v3

    full_dataset = MangaDataset(args.data_dir, size=args.size)
    full_size = len(full_dataset)
    limit = getattr(args, 'limit', 0)
    resample = limit > 0 and limit < full_size

    train_dataset = MangaDataset(args.data_dir, size=args.size, augment=True)
    val_dataset = MangaDataset(args.data_dir, size=args.size,
                               augment=getattr(args, 'augment_val', False))

    def _make_loaders():
        if resample:
            indices = _rnd.sample(range(full_size), limit)
        else:
            indices = list(range(full_size))
        n_v = max(1, len(indices) // 10)
        n_t = len(indices) - n_v
        t_loader = DataLoader(Subset(train_dataset, indices[:n_t]),
                              batch_size=args.batch_size, shuffle=True,
                              num_workers=min(2, os.cpu_count() or 1),
                              pin_memory=True, persistent_workers=False)
        v_loader = DataLoader(Subset(val_dataset, indices[n_t:]),
                              batch_size=args.batch_size,
                              num_workers=min(2, os.cpu_count() or 1),
                              pin_memory=True, persistent_workers=False)
        return t_loader, v_loader, n_t, n_v

    train_loader, val_loader, n_train, n_val = _make_loaders()
    effective = limit if resample else full_size
    print(f"Dataset: {effective}/{full_size} samples{' (resample each epoch)' if resample else ''}, "
          f"input size: {args.size}x{args.size}")
    print(f"Train: {n_train} (augmented), Val: {n_val}")

    model = MangaNetV3().to(device)
    if args.resume:
        state = torch.load(args.resume, map_location=device, weights_only=True)
        missing, unexpected = model.load_state_dict(state, strict=False)
        print(f"Resumed from: {args.resume}")
        if missing:
            print(f"  New layers (random init): {missing}")
    print(f"Model params: {count_params(model):,}")

    # Always create directories for per-epoch artifacts
    output_parent = Path(args.output).parent
    checkpoints_dir = output_parent / "checkpoints_v3"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    samples_dir = output_parent / "samples_v3"
    samples_dir.mkdir(parents=True, exist_ok=True)

    sample_every = getattr(args, 'sample_every', 1)

    l1_loss = nn.L1Loss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=30, T_mult=2
    )

    edge_weight = args.edge_weight
    bin_weight = max(args.bin_weight, 0.3)   # V3: stronger binarization for sharp lines
    ffl_weight = args.ffl_weight
    dark_boost = args.dark_boost
    line_sup_weight = 0.8
    tone_smooth_weight = 0.15   # 3x V2 — cleaner tone
    white_area_weight = 0.2     # clean white areas
    line_exist_weight = 0.5

    use_amp = device.type == "cuda"
    scaler = GradScaler("cuda", enabled=use_amp)

    best_val_loss = float("inf")
    best_composite = 0.0
    patience = 40
    stale = 0
    val_every = getattr(args, 'val_every', 1)

    try:
        for epoch in range(args.epochs):
            if resample:
                train_loader, val_loader, n_train, n_val = _make_loaders()

            model.train()
            train_total = 0.0
            pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs}",
                        leave=False, unit="batch")
            for inputs, targets, target_edges in pbar:
                inputs = inputs.to(device)
                targets = targets.to(device)
                target_edges = target_edges.to(device)

                with autocast("cuda", enabled=use_amp):
                    output, line_mask, tone_map = model(inputs)

                    loss_l1 = _weighted_l1(output, targets, dark_boost=dark_boost)
                    pred_edges = _sobel_edges_batch(output)
                    loss_edge = l1_loss(pred_edges, target_edges)
                    loss_bin = _binarization_loss(line_mask.expand(-1, 3, -1, -1))
                    loss_line_sup = _line_supervision_loss(line_mask, target_edges)
                    loss_tone_smooth = _tone_smoothness_loss(tone_map, line_mask)
                    loss_white = _white_area_loss(tone_map, targets)
                    loss_ffl = _focal_frequency_loss(output, targets)
                    loss_line_exist = torch.clamp(0.3 - line_mask.max(dim=-1)[0].max(dim=-1)[0].mean(), min=0.0)

                    loss = (loss_l1
                            + edge_weight * loss_edge
                            + bin_weight * loss_bin
                            + line_sup_weight * loss_line_sup
                            + tone_smooth_weight * loss_tone_smooth
                            + white_area_weight * loss_white
                            + ffl_weight * loss_ffl
                            + line_exist_weight * loss_line_exist)

                optimizer.zero_grad()
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

                train_total += loss.item() * inputs.size(0)
                pbar.set_postfix(loss=f"{loss.item():.4f}")
            pbar.close()

            train_total /= n_train
            scheduler.step()

            # --- Per-epoch checkpoint (always) ---
            cp_path = checkpoints_dir / f"epoch_{epoch+1:03d}.pt"
            _safe_save(model.state_dict(), cp_path)

            # Validation
            run_val = (epoch + 1) % val_every == 0 or epoch == 0
            if run_val:
                model.eval()
                val_total = 0.0
                all_preds, all_targets = [], []
                all_lines, all_tones = [], []
                with torch.no_grad():
                    for inputs, targets, target_edges in val_loader:
                        inputs = inputs.to(device)
                        targets = targets.to(device)
                        target_edges = target_edges.to(device)

                        with autocast("cuda", enabled=use_amp):
                            output, line_mask, tone_map = model(inputs)
                            loss_l1 = _weighted_l1(output, targets, dark_boost=dark_boost)
                            pred_edges = _sobel_edges_batch(output)
                            loss_edge = l1_loss(pred_edges, target_edges)
                            loss_bin = _binarization_loss(line_mask.expand(-1, 3, -1, -1))
                            loss_line_sup = _line_supervision_loss(line_mask, target_edges)
                            loss_tone_smooth = _tone_smoothness_loss(tone_map, line_mask)
                            loss_white = _white_area_loss(tone_map, targets)
                            loss_ffl = _focal_frequency_loss(output, targets)
                        val_total += (loss_l1.item()
                                      + edge_weight * loss_edge.item()
                                      + bin_weight * loss_bin.item()
                                      + line_sup_weight * loss_line_sup.item()
                                      + tone_smooth_weight * loss_tone_smooth.item()
                                      + white_area_weight * loss_white.item()
                                      + ffl_weight * loss_ffl.item()) * inputs.size(0)

                        all_preds.append(output.float().cpu())
                        all_targets.append(targets.float().cpu())
                        all_lines.append(line_mask.float().cpu())
                        all_tones.append(tone_map.float().cpu())

                val_total /= n_val

                # --- Per-epoch metrics ---
                preds_cat = torch.cat(all_preds)
                tgts_cat = torch.cat(all_targets)
                lines_cat = torch.cat(all_lines)
                tones_cat = torch.cat(all_tones)

                base_m = compute_metrics(preds_cat, tgts_cat)
                decomp_m = compute_decomposed_metrics(lines_cat, tones_cat, tgts_cat, model)
                v3_composite = composite_score_v3(base_m, decomp_m)

                epoch_metrics = {
                    "epoch": epoch + 1,
                    "train_loss": train_total,
                    "val_loss": val_total,
                    "lr": optimizer.param_groups[0]["lr"],
                    "composite_v3": v3_composite,
                    "base": base_m.to_dict(),
                    "decomposed": decomp_m.to_dict(),
                }
                metrics_path = checkpoints_dir / f"epoch_{epoch+1:03d}_metrics.json"
                with open(metrics_path, "w") as f:
                    json.dump(epoch_metrics, f, indent=2, default=lambda x: float(x))
            else:
                val_total = best_val_loss
                v3_composite = best_composite

            lr = optimizer.param_groups[0]["lr"]
            val_str = f"val={val_total:.6f}" if run_val else "val=skip"
            comp_str = f"comp_v3={v3_composite:.4f}" if run_val else ""
            print(f"Epoch {epoch+1:3d}/{args.epochs}  "
                  f"train={train_total:.6f}  {val_str}  {comp_str}  lr={lr:.2e}", flush=True)

            if run_val and val_total < best_val_loss:
                best_val_loss = val_total
                stale = 0
                _safe_save(model.state_dict(), args.output)
                print(f"  -> Saved best model (val_loss={val_total:.6f})", flush=True)
            elif run_val:
                stale += 1
                if stale >= patience:
                    print(f"  Early stopping: no improvement for {patience} epochs", flush=True)
                    break

            if run_val and v3_composite > best_composite:
                best_composite = v3_composite
                best_comp_path = Path(args.output).with_suffix('.best_composite.pt')
                _safe_save(model.state_dict(), best_comp_path)
                print(f"  -> Best composite: {v3_composite:.4f} → {best_comp_path}", flush=True)

            # Visual samples: input | prediction | target | line_mask | tone_map
            if sample_every > 0 and (epoch + 1) % sample_every == 0:
                model.eval()
                with torch.no_grad():
                    sample_in, sample_tgt, _ = next(iter(val_loader))
                    sample_out, sample_line, sample_tone = model(sample_in.to(device))
                    sample_out = sample_out.cpu()
                    sample_line = sample_line.cpu()
                    sample_tone = sample_tone.cpu()
                    n_show = min(4, sample_in.size(0))

                    rows = []
                    for i in range(n_show):
                        inp_np = (sample_in[i].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
                        out_np = (sample_out[i].clamp(0, 1).permute(1, 2, 0).numpy() * 255).astype(np.uint8)
                        tgt_np = (sample_tgt[i].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
                        line_np = (sample_line[i, 0].clamp(0, 1).numpy() * 255).astype(np.uint8)
                        line_np = np.stack([line_np] * 3, axis=-1)
                        tone_np = (sample_tone[i, 0].clamp(0, 1).numpy() * 255).astype(np.uint8)
                        tone_np = np.stack([tone_np] * 3, axis=-1)
                        rows.append(np.concatenate([inp_np, out_np, tgt_np, line_np, tone_np], axis=1))
                    grid = np.concatenate(rows, axis=0)
                    grid_bgr = cv2.cvtColor(grid, cv2.COLOR_RGB2BGR)
                    cv2.imwrite(str(samples_dir / f"epoch_{epoch+1:03d}.png"), grid_bgr)
                    print(f"  -> Sample: {samples_dir}/epoch_{epoch+1:03d}.png", flush=True)

    except KeyboardInterrupt:
        print(f"\n\nInterrupted at epoch {epoch+1}. Saving current model...", flush=True)
        _safe_save(model.state_dict(), args.output)
        print(f"Model saved to: {args.output}", flush=True)

    print(f"\nTraining complete. Best val_loss: {best_val_loss:.6f}, Best composite: {best_composite:.4f}", flush=True)
    print(f"Model saved to: {args.output}", flush=True)
    print(f"Checkpoints: {checkpoints_dir}/", flush=True)


def train_manga_v4(args):
    """Train MangaNetV4: hybrid CNN + bottleneck attention.

    Same training loop as V3 but uses MangaNetV4 architecture.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    import json
    from tqdm import tqdm
    import random as _rnd
    from torch.utils.data import Subset
    from metrics import compute_metrics, compute_decomposed_metrics, composite_score_v3

    full_dataset = MangaDataset(args.data_dir, size=args.size)
    full_size = len(full_dataset)
    limit = getattr(args, 'limit', 0)
    resample = limit > 0 and limit < full_size

    train_dataset = MangaDataset(args.data_dir, size=args.size, augment=True)
    val_dataset = MangaDataset(args.data_dir, size=args.size,
                               augment=getattr(args, 'augment_val', False))

    def _make_loaders():
        if resample:
            indices = _rnd.sample(range(full_size), limit)
        else:
            indices = list(range(full_size))
        n_v = max(1, len(indices) // 10)
        n_t = len(indices) - n_v
        t_loader = DataLoader(Subset(train_dataset, indices[:n_t]),
                              batch_size=args.batch_size, shuffle=True,
                              num_workers=min(2, os.cpu_count() or 1),
                              pin_memory=True, persistent_workers=False)
        v_loader = DataLoader(Subset(val_dataset, indices[n_t:]),
                              batch_size=args.batch_size,
                              num_workers=min(2, os.cpu_count() or 1),
                              pin_memory=True, persistent_workers=False)
        return t_loader, v_loader, n_t, n_v

    train_loader, val_loader, n_train, n_val = _make_loaders()
    effective = limit if resample else full_size
    print(f"Dataset: {effective}/{full_size} samples{' (resample each epoch)' if resample else ''}, "
          f"input size: {args.size}x{args.size}")
    print(f"Train: {n_train} (augmented), Val: {n_val}")

    model = MangaNetV4().to(device)
    if args.resume:
        state = torch.load(args.resume, map_location=device, weights_only=True)
        missing, unexpected = model.load_state_dict(state, strict=False)
        print(f"Resumed from: {args.resume}")
        if missing:
            print(f"  New layers (random init): {missing}")
    print(f"Model params: {count_params(model):,}")

    output_parent = Path(args.output).parent
    checkpoints_dir = output_parent / "checkpoints_v4"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    samples_dir = output_parent / "samples_v4"
    samples_dir.mkdir(parents=True, exist_ok=True)

    sample_every = getattr(args, 'sample_every', 1)

    l1_loss = nn.L1Loss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=30, T_mult=2
    )

    edge_weight = args.edge_weight
    bin_weight = max(args.bin_weight, 0.3)
    ffl_weight = args.ffl_weight
    dark_boost = args.dark_boost
    line_sup_weight = 0.8
    tone_smooth_weight = 0.15
    white_area_weight = 0.2
    line_exist_weight = 0.5

    use_amp = device.type == "cuda"
    scaler = GradScaler("cuda", enabled=use_amp)

    best_val_loss = float("inf")
    best_composite = 0.0
    patience = 40
    stale = 0
    val_every = getattr(args, 'val_every', 1)

    try:
        for epoch in range(args.epochs):
            if resample:
                train_loader, val_loader, n_train, n_val = _make_loaders()

            model.train()
            train_total = 0.0
            pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs}",
                        leave=False, unit="batch")
            for inputs, targets, target_edges in pbar:
                inputs = inputs.to(device)
                targets = targets.to(device)
                target_edges = target_edges.to(device)

                with autocast("cuda", enabled=use_amp):
                    output, line_mask, tone_map = model(inputs)

                    loss_l1 = _weighted_l1(output, targets, dark_boost=dark_boost)
                    pred_edges = _sobel_edges_batch(output)
                    loss_edge = l1_loss(pred_edges, target_edges)
                    loss_bin = _binarization_loss(line_mask.expand(-1, 3, -1, -1))
                    loss_line_sup = _line_supervision_loss(line_mask, target_edges)
                    loss_tone_smooth = _tone_smoothness_loss(tone_map, line_mask)
                    loss_white = _white_area_loss(tone_map, targets)
                    loss_ffl = _focal_frequency_loss(output, targets)
                    loss_line_exist = torch.clamp(0.3 - line_mask.max(dim=-1)[0].max(dim=-1)[0].mean(), min=0.0)

                    loss = (loss_l1
                            + edge_weight * loss_edge
                            + bin_weight * loss_bin
                            + line_sup_weight * loss_line_sup
                            + tone_smooth_weight * loss_tone_smooth
                            + white_area_weight * loss_white
                            + ffl_weight * loss_ffl
                            + line_exist_weight * loss_line_exist)

                optimizer.zero_grad()
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

                train_total += loss.item() * inputs.size(0)
                pbar.set_postfix(loss=f"{loss.item():.4f}")
            pbar.close()

            train_total /= n_train
            scheduler.step()

            cp_path = checkpoints_dir / f"epoch_{epoch+1:03d}.pt"
            _safe_save(model.state_dict(), cp_path)

            run_val = (epoch + 1) % val_every == 0 or epoch == 0
            if run_val:
                model.eval()
                val_total = 0.0
                all_preds, all_targets = [], []
                all_lines, all_tones = [], []
                with torch.no_grad():
                    for inputs, targets, target_edges in val_loader:
                        inputs = inputs.to(device)
                        targets = targets.to(device)
                        target_edges = target_edges.to(device)

                        with autocast("cuda", enabled=use_amp):
                            output, line_mask, tone_map = model(inputs)
                            loss_l1 = _weighted_l1(output, targets, dark_boost=dark_boost)
                            pred_edges = _sobel_edges_batch(output)
                            loss_edge = l1_loss(pred_edges, target_edges)
                            loss_bin = _binarization_loss(line_mask.expand(-1, 3, -1, -1))
                            loss_line_sup = _line_supervision_loss(line_mask, target_edges)
                            loss_tone_smooth = _tone_smoothness_loss(tone_map, line_mask)
                            loss_white = _white_area_loss(tone_map, targets)
                            loss_ffl = _focal_frequency_loss(output, targets)
                        val_total += (loss_l1.item()
                                      + edge_weight * loss_edge.item()
                                      + bin_weight * loss_bin.item()
                                      + line_sup_weight * loss_line_sup.item()
                                      + tone_smooth_weight * loss_tone_smooth.item()
                                      + white_area_weight * loss_white.item()
                                      + ffl_weight * loss_ffl.item()) * inputs.size(0)

                        all_preds.append(output.float().cpu())
                        all_targets.append(targets.float().cpu())
                        all_lines.append(line_mask.float().cpu())
                        all_tones.append(tone_map.float().cpu())

                val_total /= n_val

                preds_cat = torch.cat(all_preds)
                tgts_cat = torch.cat(all_targets)
                lines_cat = torch.cat(all_lines)
                tones_cat = torch.cat(all_tones)

                base_m = compute_metrics(preds_cat, tgts_cat)
                decomp_m = compute_decomposed_metrics(lines_cat, tones_cat, tgts_cat, model)
                v3_composite = composite_score_v3(base_m, decomp_m)

                epoch_metrics = {
                    "epoch": epoch + 1,
                    "train_loss": train_total,
                    "val_loss": val_total,
                    "lr": optimizer.param_groups[0]["lr"],
                    "composite_v3": v3_composite,
                    "base": base_m.to_dict(),
                    "decomposed": decomp_m.to_dict(),
                }
                metrics_path = checkpoints_dir / f"epoch_{epoch+1:03d}_metrics.json"
                with open(metrics_path, "w") as f:
                    json.dump(epoch_metrics, f, indent=2, default=lambda x: float(x))
            else:
                val_total = best_val_loss
                v3_composite = best_composite

            lr = optimizer.param_groups[0]["lr"]
            val_str = f"val={val_total:.6f}" if run_val else "val=skip"
            comp_str = f"comp={v3_composite:.4f}" if run_val else ""
            print(f"Epoch {epoch+1:3d}/{args.epochs}  "
                  f"train={train_total:.6f}  {val_str}  {comp_str}  lr={lr:.2e}", flush=True)

            if run_val and val_total < best_val_loss:
                best_val_loss = val_total
                stale = 0
                _safe_save(model.state_dict(), args.output)
                print(f"  -> Saved best model (val_loss={val_total:.6f})", flush=True)
            elif run_val:
                stale += 1
                if stale >= patience:
                    print(f"  Early stopping: no improvement for {patience} epochs", flush=True)
                    break

            if run_val and v3_composite > best_composite:
                best_composite = v3_composite
                best_comp_path = Path(args.output).with_suffix('.best_composite.pt')
                _safe_save(model.state_dict(), best_comp_path)
                print(f"  -> Best composite: {v3_composite:.4f} -> {best_comp_path}", flush=True)

            if sample_every > 0 and (epoch + 1) % sample_every == 0:
                model.eval()
                with torch.no_grad():
                    sample_in, sample_tgt, _ = next(iter(val_loader))
                    sample_out, sample_line, sample_tone = model(sample_in.to(device))
                    sample_out = sample_out.cpu()
                    sample_line = sample_line.cpu()
                    sample_tone = sample_tone.cpu()
                    n_show = min(4, sample_in.size(0))

                    rows = []
                    for i in range(n_show):
                        inp_np = (sample_in[i].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
                        out_np = (sample_out[i].clamp(0, 1).permute(1, 2, 0).numpy() * 255).astype(np.uint8)
                        tgt_np = (sample_tgt[i].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
                        line_np = (sample_line[i, 0].clamp(0, 1).numpy() * 255).astype(np.uint8)
                        line_np = np.stack([line_np] * 3, axis=-1)
                        tone_np = (sample_tone[i, 0].clamp(0, 1).numpy() * 255).astype(np.uint8)
                        tone_np = np.stack([tone_np] * 3, axis=-1)
                        rows.append(np.concatenate([inp_np, out_np, tgt_np, line_np, tone_np], axis=1))
                    grid = np.concatenate(rows, axis=0)
                    grid_bgr = cv2.cvtColor(grid, cv2.COLOR_RGB2BGR)
                    cv2.imwrite(str(samples_dir / f"epoch_{epoch+1:03d}.png"), grid_bgr)
                    print(f"  -> Sample: {samples_dir}/epoch_{epoch+1:03d}.png", flush=True)

    except KeyboardInterrupt:
        print(f"\n\nInterrupted at epoch {epoch+1}. Saving current model...", flush=True)
        _safe_save(model.state_dict(), args.output)
        print(f"Model saved to: {args.output}", flush=True)

    print(f"\nTraining complete. Best val_loss: {best_val_loss:.6f}, Best composite: {best_composite:.4f}", flush=True)
    print(f"Model saved to: {args.output}", flush=True)
    print(f"Checkpoints: {checkpoints_dir}/", flush=True)


def train_manga_v5(args):
    """Train MangaNetV5: freq modulation + style-aware losses + deep supervision.

    Key differences from V4:
    - 6ch input (RGB + Sobel + Laplacian + LocalContrast)
    - FreqMod in bottleneck
    - Decoder SE blocks
    - Deep supervision at H/2 and H/4
    - Style-aware losses: bimodal, line_sharpness, tone_flatness
    - Reduced dark_boost: 3.0 → 1.5
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    import json
    from tqdm import tqdm
    import random as _rnd
    from torch.utils.data import Subset
    from metrics import compute_metrics, compute_decomposed_metrics, composite_score_v3

    full_dataset = MangaDataset(args.data_dir, size=args.size)
    full_size = len(full_dataset)
    limit = getattr(args, 'limit', 0)
    resample = limit > 0 and limit < full_size

    train_dataset = MangaDataset(args.data_dir, size=args.size, augment=True)
    val_dataset = MangaDataset(args.data_dir, size=args.size,
                               augment=getattr(args, 'augment_val', False))

    def _make_loaders():
        if resample:
            indices = _rnd.sample(range(full_size), limit)
        else:
            indices = list(range(full_size))
        n_v = max(1, len(indices) // 10)
        n_t = len(indices) - n_v
        t_loader = DataLoader(Subset(train_dataset, indices[:n_t]),
                              batch_size=args.batch_size, shuffle=True,
                              num_workers=min(2, os.cpu_count() or 1),
                              pin_memory=True, persistent_workers=False)
        v_loader = DataLoader(Subset(val_dataset, indices[n_t:]),
                              batch_size=args.batch_size,
                              num_workers=min(2, os.cpu_count() or 1),
                              pin_memory=True, persistent_workers=False)
        return t_loader, v_loader, n_t, n_v

    train_loader, val_loader, n_train, n_val = _make_loaders()
    effective = limit if resample else full_size
    print(f"Dataset: {effective}/{full_size} samples{' (resample each epoch)' if resample else ''}, "
          f"input size: {args.size}x{args.size}")
    print(f"Train: {n_train} (augmented), Val: {n_val}")

    model = MangaNetV5().to(device)
    if args.resume:
        state = torch.load(args.resume, map_location=device, weights_only=True)
        missing, unexpected = model.load_state_dict(state, strict=False)
        print(f"Resumed from: {args.resume}")
        if missing:
            print(f"  New layers (random init): {missing}")
    print(f"Model params: {count_params(model):,}")

    output_parent = Path(args.output).parent
    checkpoints_dir = output_parent / "checkpoints_v5"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    samples_dir = output_parent / "samples_v5"
    samples_dir.mkdir(parents=True, exist_ok=True)

    sample_every = getattr(args, 'sample_every', 1)

    l1_loss = nn.L1Loss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=30, T_mult=2
    )

    edge_weight = args.edge_weight
    bin_weight = max(args.bin_weight, 0.3)
    ffl_weight = args.ffl_weight
    dark_boost = min(args.dark_boost, 1.5)   # V5: reduced from 3.0 → cap at 1.5
    line_sup_weight = 0.8
    tone_smooth_weight = 0.15
    white_area_weight = 0.2
    line_exist_weight = 0.5
    # V5 style-aware loss weights
    bimodal_weight = 0.1
    line_sharp_weight = 0.05
    tone_flat_weight = 0.1
    # Deep supervision weights
    ds_half_weight = 0.3
    ds_quarter_weight = 0.1

    use_amp = device.type == "cuda"
    scaler = GradScaler("cuda", enabled=use_amp)

    best_val_loss = float("inf")
    best_composite = 0.0
    patience = 40
    stale = 0
    val_every = getattr(args, 'val_every', 1)

    def _compute_loss(output, line_mask, tone_map, targets, target_edges):
        """Compute full loss for one scale."""
        loss_l1 = _weighted_l1(output, targets, dark_boost=dark_boost)
        pred_edges = _sobel_edges_batch(output)
        loss_edge = l1_loss(pred_edges, target_edges)
        loss_bin = _binarization_loss(line_mask.expand(-1, 3, -1, -1))
        loss_line_sup = _line_supervision_loss(line_mask, target_edges)
        loss_tone_smooth = _tone_smoothness_loss(tone_map, line_mask)
        loss_white = _white_area_loss(tone_map, targets)
        loss_ffl = _focal_frequency_loss(output, targets)
        loss_line_exist = torch.clamp(0.3 - line_mask.max(dim=-1)[0].max(dim=-1)[0].mean(), min=0.0)
        # V5 style-aware losses
        loss_bimodal = _bimodal_loss(output)
        loss_line_sharp = _line_sharpness_loss(line_mask)
        loss_tone_flat = _tone_flatness_loss(tone_map, line_mask)

        return (loss_l1
                + edge_weight * loss_edge
                + bin_weight * loss_bin
                + line_sup_weight * loss_line_sup
                + tone_smooth_weight * loss_tone_smooth
                + white_area_weight * loss_white
                + ffl_weight * loss_ffl
                + line_exist_weight * loss_line_exist
                + bimodal_weight * loss_bimodal
                + line_sharp_weight * loss_line_sharp
                + tone_flat_weight * loss_tone_flat)

    try:
        for epoch in range(args.epochs):
            if resample:
                train_loader, val_loader, n_train, n_val = _make_loaders()

            model.train()
            train_total = 0.0
            pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs}",
                        leave=False, unit="batch")
            for inputs, targets, target_edges in pbar:
                inputs = inputs.to(device)
                targets = targets.to(device)
                target_edges = target_edges.to(device)

                with autocast("cuda", enabled=use_amp):
                    results = model(inputs, deep_supervision=True)
                    output, line_mask, tone_map = results[0], results[1], results[2]

                    # Main loss (full resolution)
                    loss = _compute_loss(output, line_mask, tone_map, targets, target_edges)

                    # Deep supervision: H/2
                    out_h2, line_h2, tone_h2 = results[3], results[4], results[5]
                    tgt_h2 = F.interpolate(targets, scale_factor=0.5, mode="bilinear", align_corners=False)
                    edges_h2 = F.interpolate(target_edges, scale_factor=0.5, mode="bilinear", align_corners=False)
                    loss = loss + ds_half_weight * _compute_loss(out_h2, line_h2, tone_h2, tgt_h2, edges_h2)

                    # Deep supervision: H/4
                    out_h4, line_h4, tone_h4 = results[6], results[7], results[8]
                    tgt_h4 = F.interpolate(targets, scale_factor=0.25, mode="bilinear", align_corners=False)
                    edges_h4 = F.interpolate(target_edges, scale_factor=0.25, mode="bilinear", align_corners=False)
                    loss = loss + ds_quarter_weight * _compute_loss(out_h4, line_h4, tone_h4, tgt_h4, edges_h4)

                optimizer.zero_grad()
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

                train_total += loss.item() * inputs.size(0)
                pbar.set_postfix(loss=f"{loss.item():.4f}")
            pbar.close()

            train_total /= n_train
            scheduler.step()

            cp_path = checkpoints_dir / f"epoch_{epoch+1:03d}.pt"
            _safe_save(model.state_dict(), cp_path)

            run_val = (epoch + 1) % val_every == 0 or epoch == 0
            if run_val:
                model.eval()
                val_total = 0.0
                all_preds, all_targets = [], []
                all_lines, all_tones = [], []
                with torch.no_grad():
                    for inputs, targets, target_edges in val_loader:
                        inputs = inputs.to(device)
                        targets = targets.to(device)
                        target_edges = target_edges.to(device)

                        with autocast("cuda", enabled=use_amp):
                            output, line_mask, tone_map = model(inputs)
                            loss_l1 = _weighted_l1(output, targets, dark_boost=dark_boost)
                            pred_edges = _sobel_edges_batch(output)
                            loss_edge = l1_loss(pred_edges, target_edges)
                            loss_bin = _binarization_loss(line_mask.expand(-1, 3, -1, -1))
                            loss_line_sup = _line_supervision_loss(line_mask, target_edges)
                            loss_tone_smooth = _tone_smoothness_loss(tone_map, line_mask)
                            loss_white = _white_area_loss(tone_map, targets)
                            loss_ffl = _focal_frequency_loss(output, targets)
                            loss_bimodal = _bimodal_loss(output)
                            loss_line_sharp = _line_sharpness_loss(line_mask)
                            loss_tone_flat = _tone_flatness_loss(tone_map, line_mask)
                        val_total += (loss_l1.item()
                                      + edge_weight * loss_edge.item()
                                      + bin_weight * loss_bin.item()
                                      + line_sup_weight * loss_line_sup.item()
                                      + tone_smooth_weight * loss_tone_smooth.item()
                                      + white_area_weight * loss_white.item()
                                      + ffl_weight * loss_ffl.item()
                                      + bimodal_weight * loss_bimodal.item()
                                      + line_sharp_weight * loss_line_sharp.item()
                                      + tone_flat_weight * loss_tone_flat.item()) * inputs.size(0)

                        all_preds.append(output.float().cpu())
                        all_targets.append(targets.float().cpu())
                        all_lines.append(line_mask.float().cpu())
                        all_tones.append(tone_map.float().cpu())

                val_total /= n_val

                preds_cat = torch.cat(all_preds)
                tgts_cat = torch.cat(all_targets)
                lines_cat = torch.cat(all_lines)
                tones_cat = torch.cat(all_tones)

                base_m = compute_metrics(preds_cat, tgts_cat)
                decomp_m = compute_decomposed_metrics(lines_cat, tones_cat, tgts_cat, model)
                v3_composite = composite_score_v3(base_m, decomp_m)

                epoch_metrics = {
                    "epoch": epoch + 1,
                    "train_loss": train_total,
                    "val_loss": val_total,
                    "lr": optimizer.param_groups[0]["lr"],
                    "composite_v3": v3_composite,
                    "base": base_m.to_dict(),
                    "decomposed": decomp_m.to_dict(),
                }
                metrics_path = checkpoints_dir / f"epoch_{epoch+1:03d}_metrics.json"
                with open(metrics_path, "w") as f:
                    json.dump(epoch_metrics, f, indent=2, default=lambda x: float(x))
            else:
                val_total = best_val_loss
                v3_composite = best_composite

            lr = optimizer.param_groups[0]["lr"]
            val_str = f"val={val_total:.6f}" if run_val else "val=skip"
            comp_str = f"comp={v3_composite:.4f}" if run_val else ""
            print(f"Epoch {epoch+1:3d}/{args.epochs}  "
                  f"train={train_total:.6f}  {val_str}  {comp_str}  lr={lr:.2e}", flush=True)

            if run_val and val_total < best_val_loss:
                best_val_loss = val_total
                stale = 0
                _safe_save(model.state_dict(), args.output)
                print(f"  -> Saved best model (val_loss={val_total:.6f})", flush=True)
            elif run_val:
                stale += 1
                if stale >= patience:
                    print(f"  Early stopping: no improvement for {patience} epochs", flush=True)
                    break

            if run_val and v3_composite > best_composite:
                best_composite = v3_composite
                best_comp_path = Path(args.output).with_suffix('.best_composite.pt')
                _safe_save(model.state_dict(), best_comp_path)
                print(f"  -> Best composite: {v3_composite:.4f} -> {best_comp_path}", flush=True)

            if sample_every > 0 and (epoch + 1) % sample_every == 0:
                model.eval()
                with torch.no_grad():
                    sample_in, sample_tgt, _ = next(iter(val_loader))
                    sample_out, sample_line, sample_tone = model(sample_in.to(device))
                    sample_out = sample_out.cpu()
                    sample_line = sample_line.cpu()
                    sample_tone = sample_tone.cpu()
                    n_show = min(4, sample_in.size(0))

                    rows = []
                    for i in range(n_show):
                        inp_np = (sample_in[i].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
                        out_np = (sample_out[i].clamp(0, 1).permute(1, 2, 0).numpy() * 255).astype(np.uint8)
                        tgt_np = (sample_tgt[i].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
                        line_np = (sample_line[i, 0].clamp(0, 1).numpy() * 255).astype(np.uint8)
                        line_np = np.stack([line_np] * 3, axis=-1)
                        tone_np = (sample_tone[i, 0].clamp(0, 1).numpy() * 255).astype(np.uint8)
                        tone_np = np.stack([tone_np] * 3, axis=-1)
                        rows.append(np.concatenate([inp_np, out_np, tgt_np, line_np, tone_np], axis=1))
                    grid = np.concatenate(rows, axis=0)
                    grid_bgr = cv2.cvtColor(grid, cv2.COLOR_RGB2BGR)
                    cv2.imwrite(str(samples_dir / f"epoch_{epoch+1:03d}.png"), grid_bgr)
                    print(f"  -> Sample: {samples_dir}/epoch_{epoch+1:03d}.png", flush=True)

    except KeyboardInterrupt:
        print(f"\n\nInterrupted at epoch {epoch+1}. Saving current model...", flush=True)
        _safe_save(model.state_dict(), args.output)
        print(f"Model saved to: {args.output}", flush=True)

    print(f"\nTraining complete. Best val_loss: {best_val_loss:.6f}, Best composite: {best_composite:.4f}", flush=True)
    print(f"Model saved to: {args.output}", flush=True)
    print(f"Checkpoints: {checkpoints_dir}/", flush=True)


def train_manga_v6(args):
    """Train MangaNetV6: V5-freq architecture + optional V-JEPA feature distillation.

    The base loop is identical to V5 (6ch input, deep supervision, style-aware losses,
    dark_boost capped at 1.5). When `--distill-vjepa` is set, a V-JEPA (or DINOv2)
    teacher is loaded in eval and a cosine-distance loss is added between the
    student's projected bottleneck feature and the teacher latent. Teacher is never
    shipped in the .lmw — inference is identical to V5 in size.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    import json
    from tqdm import tqdm
    import random as _rnd
    from torch.utils.data import Subset
    from metrics import compute_metrics, compute_decomposed_metrics, composite_score_v3

    full_dataset = MangaDataset(args.data_dir, size=args.size)
    full_size = len(full_dataset)
    limit = getattr(args, 'limit', 0)
    resample = limit > 0 and limit < full_size

    train_dataset = MangaDataset(args.data_dir, size=args.size, augment=True)
    val_dataset = MangaDataset(args.data_dir, size=args.size,
                               augment=getattr(args, 'augment_val', False))

    def _make_loaders():
        if resample:
            indices = _rnd.sample(range(full_size), limit)
        else:
            indices = list(range(full_size))
        n_v = max(1, len(indices) // 10)
        n_t = len(indices) - n_v
        t_loader = DataLoader(Subset(train_dataset, indices[:n_t]),
                              batch_size=args.batch_size, shuffle=True,
                              num_workers=min(2, os.cpu_count() or 1),
                              pin_memory=True, persistent_workers=False)
        v_loader = DataLoader(Subset(val_dataset, indices[n_t:]),
                              batch_size=args.batch_size,
                              num_workers=min(2, os.cpu_count() or 1),
                              pin_memory=True, persistent_workers=False)
        return t_loader, v_loader, n_t, n_v

    train_loader, val_loader, n_train, n_val = _make_loaders()
    effective = limit if resample else full_size
    print(f"Dataset: {effective}/{full_size} samples"
          f"{' (resample each epoch)' if resample else ''}, "
          f"input size: {args.size}x{args.size}")
    print(f"Train: {n_train} (augmented), Val: {n_val}")

    model_class = getattr(args, '_model_class', MangaNetV6)
    model = model_class().to(device)
    if args.resume:
        state = torch.load(args.resume, map_location=device, weights_only=True)
        state = MangaNetV6.remap_v5_keys(state)
        if model_class is MangaNetV7:
            state = MangaNetV7.remap_v6_keys(state)
        missing, unexpected = model.load_state_dict(state, strict=False)
        print(f"Resumed from: {args.resume}")
        if missing:
            lora_missing = [k for k in missing if "lora" in k.lower()]
            other = [k for k in missing if "lora" not in k.lower()]
            if lora_missing:
                print(f"  LoRA (random init): {len(lora_missing)} keys")
            if other:
                print(f"  Other new layers: {len(other)} ({other[:3]}...)")
        if unexpected:
            print(f"  Dropped (not in target): {len(unexpected)}")
    print(f"Model params: {count_params(model):,}")

    # Optional V-JEPA feature distillation
    distiller = None
    distill_adapter = None
    distill_weight = float(getattr(args, 'distill_weight', 0.0))
    if getattr(args, 'distill_vjepa', False):
        prefer = getattr(args, 'distill_backend', 'auto')
        distiller = VJepaDistiller(device=device, prefer=prefer)
        distill_adapter = VJepaAdapter(in_channels=80, out_dim=distiller.feat_dim).to(device)
        print(f"Distillation ON: teacher={distiller.backend}, feat_dim={distiller.feat_dim}, "
              f"adapter params={count_params(distill_adapter):,}, weight={distill_weight}")

    output_parent = Path(args.output).parent
    checkpoints_dir = output_parent / getattr(args, '_checkpoints_subdir', 'checkpoints_v6')
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    samples_dir = output_parent / getattr(args, '_samples_subdir', 'samples_v6')
    samples_dir.mkdir(parents=True, exist_ok=True)
    sample_every = getattr(args, 'sample_every', 1)

    # Continue-aware epoch numbering: if --resume and checkpoints_dir already has
    # epoch_NNN.pt files, continue numbering from max+1 instead of overwriting.
    # Seeds best_val_loss / best_composite from existing metrics so new run does
    # not lose historical best.
    import re
    start_epoch = 0
    if args.resume:
        existing_cp = sorted(checkpoints_dir.glob("epoch_*.pt"))
        nums = [int(re.search(r'epoch_(\d+)\.pt', p.name).group(1))
                for p in existing_cp
                if re.search(r'epoch_(\d+)\.pt', p.name)]
        if nums:
            start_epoch = max(nums)
            print(f"Resume numbering: continuing from epoch {start_epoch + 1} "
                  f"(found {len(nums)} prior checkpoints)", flush=True)

    l1_loss = nn.L1Loss()
    trainable = list(model.parameters())
    if distill_adapter is not None:
        trainable += list(distill_adapter.parameters())
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=30, T_mult=2
    )

    edge_weight = args.edge_weight
    bin_weight = max(args.bin_weight, 0.3)
    ffl_weight = args.ffl_weight
    dark_boost = min(args.dark_boost, 1.5)
    line_sup_weight = 0.8
    tone_smooth_weight = 0.15
    white_area_weight = 0.2
    line_exist_weight = 0.5
    bimodal_weight = 0.1
    line_sharp_weight = 0.05
    tone_flat_weight = 0.1
    ds_half_weight = 0.3
    ds_quarter_weight = 0.1

    use_amp = device.type == "cuda"
    scaler = GradScaler("cuda", enabled=use_amp)

    best_val_loss = float("inf")
    best_composite = 0.0
    patience = 40
    stale = 0
    val_every = getattr(args, 'val_every', 1)

    # Seed best values from historical metrics jsons on continue.
    if start_epoch > 0:
        import json as _json
        for jp in sorted(checkpoints_dir.glob("epoch_*_metrics.json")):
            try:
                m = _json.load(open(jp))
                if m.get("val_loss", float("inf")) < best_val_loss:
                    best_val_loss = float(m["val_loss"])
                if m.get("composite_v3", 0) > best_composite:
                    best_composite = float(m["composite_v3"])
            except Exception:
                pass
        print(f"Seeded from history: best_val={best_val_loss:.6f}, "
              f"best_comp={best_composite:.4f}", flush=True)

    def _compute_loss(output, line_mask, tone_map, targets, target_edges):
        loss_l1 = _weighted_l1(output, targets, dark_boost=dark_boost)
        pred_edges = _sobel_edges_batch(output)
        loss_edge = l1_loss(pred_edges, target_edges)
        loss_bin = _binarization_loss(line_mask.expand(-1, 3, -1, -1))
        loss_line_sup = _line_supervision_loss(line_mask, target_edges)
        loss_tone_smooth = _tone_smoothness_loss(tone_map, line_mask)
        loss_white = _white_area_loss(tone_map, targets)
        loss_ffl = _focal_frequency_loss(output, targets)
        loss_line_exist = torch.clamp(
            0.3 - line_mask.max(dim=-1)[0].max(dim=-1)[0].mean(), min=0.0)
        loss_bimodal = _bimodal_loss(output)
        loss_line_sharp = _line_sharpness_loss(line_mask)
        loss_tone_flat = _tone_flatness_loss(tone_map, line_mask)
        return (loss_l1
                + edge_weight * loss_edge
                + bin_weight * loss_bin
                + line_sup_weight * loss_line_sup
                + tone_smooth_weight * loss_tone_smooth
                + white_area_weight * loss_white
                + ffl_weight * loss_ffl
                + line_exist_weight * loss_line_exist
                + bimodal_weight * loss_bimodal
                + line_sharp_weight * loss_line_sharp
                + tone_flat_weight * loss_tone_flat)

    try:
        for epoch in range(args.epochs):
            ep_num   = start_epoch + epoch + 1
            ep_total = start_epoch + args.epochs
            if resample:
                train_loader, val_loader, n_train, n_val = _make_loaders()

            model.train()
            train_total = 0.0
            pbar = tqdm(train_loader, desc=f"Epoch {ep_num}/{ep_total}",
                        leave=False, unit="batch")
            for inputs, targets, target_edges in pbar:
                inputs = inputs.to(device)
                targets = targets.to(device)
                target_edges = target_edges.to(device)

                with autocast("cuda", enabled=use_amp):
                    results = model(inputs, deep_supervision=True,
                                    return_bottleneck=distiller is not None)
                    output, line_mask, tone_map = results[0], results[1], results[2]
                    loss = _compute_loss(output, line_mask, tone_map, targets, target_edges)

                    out_h2, line_h2, tone_h2 = results[3], results[4], results[5]
                    tgt_h2 = F.interpolate(targets, scale_factor=0.5,
                                           mode="bilinear", align_corners=False)
                    edges_h2 = F.interpolate(target_edges, scale_factor=0.5,
                                             mode="bilinear", align_corners=False)
                    loss = loss + ds_half_weight * _compute_loss(
                        out_h2, line_h2, tone_h2, tgt_h2, edges_h2)

                    out_h4, line_h4, tone_h4 = results[6], results[7], results[8]
                    tgt_h4 = F.interpolate(targets, scale_factor=0.25,
                                           mode="bilinear", align_corners=False)
                    edges_h4 = F.interpolate(target_edges, scale_factor=0.25,
                                             mode="bilinear", align_corners=False)
                    loss = loss + ds_quarter_weight * _compute_loss(
                        out_h4, line_h4, tone_h4, tgt_h4, edges_h4)

                    if distiller is not None:
                        bottleneck = results[9]
                        student_proj = distill_adapter(bottleneck)
                        # Teacher sees the photo (inputs[:, :3] — drop aux channels)
                        teacher_feat = distiller.extract(inputs[:, :3])
                        loss_distill = _feature_distill_loss(student_proj, teacher_feat)
                        loss = loss + distill_weight * loss_distill

                optimizer.zero_grad()
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

                train_total += loss.item() * inputs.size(0)
                pbar.set_postfix(loss=f"{loss.item():.4f}")
            pbar.close()

            train_total /= n_train
            scheduler.step()

            cp_path = checkpoints_dir / f"epoch_{ep_num:03d}.pt"
            _safe_save(model.state_dict(), cp_path)

            run_val = (epoch + 1) % val_every == 0 or epoch == 0
            if run_val:
                model.eval()
                val_total = 0.0
                all_preds, all_targets = [], []
                all_lines, all_tones = [], []
                with torch.no_grad():
                    for inputs, targets, target_edges in val_loader:
                        inputs = inputs.to(device)
                        targets = targets.to(device)
                        target_edges = target_edges.to(device)
                        with autocast("cuda", enabled=use_amp):
                            output, line_mask, tone_map = model(inputs)
                            val_total += _compute_loss(
                                output, line_mask, tone_map,
                                targets, target_edges).item() * inputs.size(0)
                        all_preds.append(output.float().cpu())
                        all_targets.append(targets.float().cpu())
                        all_lines.append(line_mask.float().cpu())
                        all_tones.append(tone_map.float().cpu())

                val_total /= n_val
                preds_cat = torch.cat(all_preds)
                tgts_cat = torch.cat(all_targets)
                lines_cat = torch.cat(all_lines)
                tones_cat = torch.cat(all_tones)

                base_m = compute_metrics(preds_cat, tgts_cat)
                decomp_m = compute_decomposed_metrics(lines_cat, tones_cat, tgts_cat, model)
                v3_composite = composite_score_v3(base_m, decomp_m)

                epoch_metrics = {
                    "epoch": ep_num,
                    "train_loss": train_total,
                    "val_loss": val_total,
                    "lr": optimizer.param_groups[0]["lr"],
                    "composite_v3": v3_composite,
                    "distill": bool(distiller is not None),
                    "base": base_m.to_dict(),
                    "decomposed": decomp_m.to_dict(),
                }
                with open(checkpoints_dir / f"epoch_{ep_num:03d}_metrics.json", "w") as f:
                    json.dump(epoch_metrics, f, indent=2, default=lambda x: float(x))
            else:
                val_total = best_val_loss
                v3_composite = best_composite

            lr = optimizer.param_groups[0]["lr"]
            val_str = f"val={val_total:.6f}" if run_val else "val=skip"
            comp_str = f"comp={v3_composite:.4f}" if run_val else ""
            print(f"Epoch {ep_num:3d}/{ep_total}  "
                  f"train={train_total:.6f}  {val_str}  {comp_str}  lr={lr:.2e}", flush=True)

            if run_val and val_total < best_val_loss:
                best_val_loss = val_total
                stale = 0
                _safe_save(model.state_dict(), args.output)
                print(f"  -> Saved best model (val_loss={val_total:.6f})", flush=True)
            elif run_val:
                stale += 1
                if stale >= patience:
                    print(f"  Early stopping: no improvement for {patience} epochs", flush=True)
                    break

            if run_val and v3_composite > best_composite:
                best_composite = v3_composite
                best_comp_path = Path(args.output).with_suffix('.best_composite.pt')
                _safe_save(model.state_dict(), best_comp_path)
                print(f"  -> Best composite: {v3_composite:.4f} -> {best_comp_path}", flush=True)

            if sample_every > 0 and (epoch + 1) % sample_every == 0:
                model.eval()
                with torch.no_grad():
                    sample_in, sample_tgt, _ = next(iter(val_loader))
                    sample_out, sample_line, sample_tone = model(sample_in.to(device))
                    sample_out = sample_out.cpu()
                    sample_line = sample_line.cpu()
                    sample_tone = sample_tone.cpu()
                    n_show = min(4, sample_in.size(0))
                    rows = []
                    for i in range(n_show):
                        inp_np = (sample_in[i].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
                        out_np = (sample_out[i].clamp(0, 1).permute(1, 2, 0).numpy() * 255).astype(np.uint8)
                        tgt_np = (sample_tgt[i].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
                        line_np = (sample_line[i, 0].clamp(0, 1).numpy() * 255).astype(np.uint8)
                        line_np = np.stack([line_np] * 3, axis=-1)
                        tone_np = (sample_tone[i, 0].clamp(0, 1).numpy() * 255).astype(np.uint8)
                        tone_np = np.stack([tone_np] * 3, axis=-1)
                        rows.append(np.concatenate([inp_np, out_np, tgt_np, line_np, tone_np], axis=1))
                    grid = np.concatenate(rows, axis=0)
                    grid_bgr = cv2.cvtColor(grid, cv2.COLOR_RGB2BGR)
                    cv2.imwrite(str(samples_dir / f"epoch_{ep_num:03d}.png"), grid_bgr)
                    print(f"  -> Sample: {samples_dir}/epoch_{ep_num:03d}.png", flush=True)

    except KeyboardInterrupt:
        print(f"\n\nInterrupted at epoch {ep_num}. Saving current model...", flush=True)
        _safe_save(model.state_dict(), args.output)

    print(f"\nTraining complete. Best val_loss: {best_val_loss:.6f}, "
          f"Best composite: {best_composite:.4f}", flush=True)
    print(f"Model saved to: {args.output}", flush=True)
    print(f"Checkpoints: {checkpoints_dir}/", flush=True)


def train_manga_v7(args):
    """Train MangaNetV7 — same pipeline as V6 but with Swin window attention."""
    args._model_class = MangaNetV7
    args._checkpoints_subdir = "checkpoints_v7"
    args._samples_subdir = "samples_v7"
    args._v6_compat_remap = True
    train_manga_v6(args)


def train_manga_v7_mini(args):
    """Distill a frozen V7 teacher into compact MangaNetV7Mini (~34K params).

    V7Mini is **not** trained from scratch on ground truth only — it would just be
    a small network competing on the same task with 6× less capacity. Instead, a
    fully-trained V7 (path via --teacher) is frozen and used as a soft-label
    provider: student mimics V7's pixel output, its line_mask, its tone_map, and
    its bottleneck feature map. Ground-truth loss keeps the student grounded.

    Loss weights (empirical defaults):
        1.0  reconstruction stack (weighted_l1 + edge + bin + … + style-aware)
        1.5  L1(student_output, teacher_output)
        0.3  L1(student_line,   teacher_line)
        0.3  L1(student_tone,   teacher_tone)
        0.2  1 − cos(adapter(student_bn_40ch), teacher_bn_80ch)
        0.05 optional DINOv2 feature match (if --distill-vjepa, low weight
              since V7 already carries that signal)
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    import json
    from tqdm import tqdm
    import random as _rnd
    import torch.nn.functional as F
    from torch.utils.data import Subset
    from metrics import compute_metrics, compute_decomposed_metrics, composite_score_v3

    teacher_path = getattr(args, "teacher", None) or args.resume
    if not teacher_path:
        raise SystemExit("V7Mini is distillation from a V7 teacher: "
                         "pass --teacher <v7_checkpoint.pt> (or reuse --resume).")

    teacher = MangaNetV7().to(device)
    tstate = torch.load(teacher_path, map_location=device, weights_only=True)
    tstate = MangaNetV6.remap_v5_keys(tstate)
    tstate = MangaNetV7.remap_v6_keys(tstate)
    t_missing, t_unexpected = teacher.load_state_dict(tstate, strict=False)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False
    print(f"Teacher V7: {teacher_path}  params={count_params(teacher):,}  "
          f"(missing={len(t_missing)}, unexpected={len(t_unexpected)})")

    full_dataset = MangaDataset(args.data_dir, size=args.size)
    full_size = len(full_dataset)
    limit = getattr(args, 'limit', 0)
    resample = limit > 0 and limit < full_size

    train_dataset = MangaDataset(args.data_dir, size=args.size, augment=True)
    val_dataset   = MangaDataset(args.data_dir, size=args.size,
                                 augment=getattr(args, 'augment_val', False))

    def _make_loaders():
        if resample:
            indices = _rnd.sample(range(full_size), limit)
        else:
            indices = list(range(full_size))
        n_v = max(1, len(indices) // 10)
        n_t = len(indices) - n_v
        t_loader = DataLoader(Subset(train_dataset, indices[:n_t]),
                              batch_size=args.batch_size, shuffle=True,
                              num_workers=min(2, os.cpu_count() or 1),
                              pin_memory=True)
        v_loader = DataLoader(Subset(val_dataset, indices[n_t:]),
                              batch_size=args.batch_size,
                              num_workers=min(2, os.cpu_count() or 1),
                              pin_memory=True)
        return t_loader, v_loader, n_t, n_v

    train_loader, val_loader, n_train, n_val = _make_loaders()
    effective = limit if resample else full_size
    print(f"Dataset: {effective}/{full_size} samples"
          f"{' (resample each epoch)' if resample else ''}, size {args.size}x{args.size}")
    print(f"Train: {n_train} (augmented), Val: {n_val}")

    model = MangaNetV7Mini().to(device)
    student_resume = getattr(args, "student_resume", None)
    if student_resume:
        rstate = torch.load(student_resume, map_location=device, weights_only=True)
        missing, unexpected = model.load_state_dict(rstate, strict=False)
        if missing or unexpected:
            print(f"Student resume: missing={len(missing)}, unexpected={len(unexpected)}")
    print(f"Student MangaNetV7Mini params: {count_params(model):,}")

    # Bottleneck feature adapter: student 40-ch @ H/8 → teacher 80-ch @ H/8.
    bn_adapter = nn.Sequential(
        nn.Conv2d(40, 64, 1, bias=True),
        nn.ReLU(inplace=True),
        nn.Conv2d(64, 80, 1, bias=True),
    ).to(device)
    print(f"BN adapter (40→80): {count_params(bn_adapter):,} params")

    distiller = None
    distill_adapter = None
    distill_weight = float(getattr(args, 'distill_weight', 0.05))
    if getattr(args, 'distill_vjepa', False):
        prefer = getattr(args, 'distill_backend', 'auto')
        distiller = VJepaDistiller(device=device, prefer=prefer)
        distill_adapter = VJepaAdapter(in_channels=40, out_dim=distiller.feat_dim).to(device)
        print(f"Optional DINOv2 distill ON: {distiller.backend}, weight={distill_weight}")

    output_parent = Path(args.output).parent
    checkpoints_dir = output_parent / "checkpoints_v7_mini"
    samples_dir     = output_parent / "samples_v7_mini"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    samples_dir.mkdir(parents=True, exist_ok=True)
    sample_every = getattr(args, 'sample_every', 1)

    l1_loss = nn.L1Loss()
    trainable = list(model.parameters()) + list(bn_adapter.parameters())
    if distill_adapter is not None:
        trainable += list(distill_adapter.parameters())
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=30, T_mult=2)

    # Ground-truth loss weights (same semantics as V6 train)
    edge_weight        = args.edge_weight
    bin_weight         = max(args.bin_weight, 0.3)
    ffl_weight         = args.ffl_weight
    dark_boost         = min(args.dark_boost, 1.5)
    line_sup_weight    = 0.8
    tone_smooth_weight = 0.15
    white_area_weight  = 0.2
    line_exist_weight  = 0.5
    bimodal_weight     = 0.1
    line_sharp_weight  = 0.05
    tone_flat_weight   = 0.1

    # Teacher-imitation weights (V7 distillation)
    w_teacher_out     = 1.5
    w_teacher_line    = 0.3
    w_teacher_tone    = 0.3
    w_teacher_feature = 0.2

    use_amp = device.type == "cuda"
    scaler = GradScaler("cuda", enabled=use_amp)

    best_val_loss = float("inf")
    best_composite = 0.0
    val_every = getattr(args, 'val_every', 1)

    def _compute_loss(output, line_mask, tone_map, targets, target_edges):
        loss_l1        = _weighted_l1(output, targets, dark_boost=dark_boost)
        pred_edges     = _sobel_edges_batch(output)
        loss_edge      = l1_loss(pred_edges, target_edges)
        loss_bin       = _binarization_loss(line_mask.expand(-1, 3, -1, -1))
        loss_line_sup  = _line_supervision_loss(line_mask, target_edges)
        loss_tone_sm   = _tone_smoothness_loss(tone_map, line_mask)
        loss_white     = _white_area_loss(tone_map, targets)
        loss_ffl       = _focal_frequency_loss(output, targets)
        loss_line_ex   = torch.clamp(
            0.3 - line_mask.max(dim=-1)[0].max(dim=-1)[0].mean(), min=0.0)
        loss_bimodal   = _bimodal_loss(output)
        loss_sharp     = _line_sharpness_loss(line_mask)
        loss_flat      = _tone_flatness_loss(tone_map, line_mask)
        return (loss_l1
                + edge_weight * loss_edge
                + bin_weight * loss_bin
                + line_sup_weight * loss_line_sup
                + tone_smooth_weight * loss_tone_sm
                + white_area_weight * loss_white
                + ffl_weight * loss_ffl
                + line_exist_weight * loss_line_ex
                + bimodal_weight * loss_bimodal
                + line_sharp_weight * loss_sharp
                + tone_flat_weight * loss_flat)

    try:
        for epoch in range(args.epochs):
            if resample:
                train_loader, val_loader, n_train, n_val = _make_loaders()
            model.train()
            train_total = 0.0
            pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs}",
                        leave=False, unit="batch")
            for inputs, targets, target_edges in pbar:
                inputs = inputs.to(device); targets = targets.to(device)
                target_edges = target_edges.to(device)

                # Teacher forward (frozen, no grad). Same style_idx for both so the
                # student imitates exactly what the teacher would produce on this
                # image+style pair. Using a random idx per batch covers all 8 styles
                # over the epoch.
                style_idx = int(torch.randint(teacher.n_styles, (1,)).item())
                with torch.no_grad():
                    out_t, line_t, tone_t, bn_t = teacher(
                        inputs, style_idx=style_idx, return_bottleneck=True)

                with autocast("cuda", enabled=use_amp):
                    out, line, tone, feat = model(
                        inputs, style_idx=style_idx, return_bottleneck=True)

                    loss_gt = _compute_loss(out, line, tone, targets, target_edges)

                    # Teacher output imitation
                    loss_out  = w_teacher_out  * l1_loss(out,  out_t.detach())
                    loss_line = w_teacher_line * l1_loss(line, line_t.detach())
                    loss_tone = w_teacher_tone * l1_loss(tone, tone_t.detach())

                    # Bottleneck feature match: 40ch student → 80ch teacher via adapter
                    proj_bn = bn_adapter(feat)   # (B, 80, H/8, W/8)
                    s_vec = F.normalize(proj_bn.flatten(1),        dim=1)
                    t_vec = F.normalize(bn_t.detach().flatten(1),  dim=1)
                    loss_bn = w_teacher_feature * (1.0 - (s_vec * t_vec).sum(dim=1)).mean()

                    loss = loss_gt + loss_out + loss_line + loss_tone + loss_bn

                    if distiller is not None:
                        student_proj = distill_adapter(feat)
                        teacher_feat = distiller.extract(inputs[:, :3])
                        loss = loss + distill_weight * _feature_distill_loss(
                            student_proj, teacher_feat)

                optimizer.zero_grad()
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                train_total += loss.item() * inputs.size(0)
                pbar.set_postfix(loss=f"{loss.item():.4f}",
                                 gt=f"{loss_gt.item():.2f}", t=f"{loss_out.item():.2f}")
            pbar.close()
            train_total /= n_train
            scheduler.step()

            _safe_save(model.state_dict(), checkpoints_dir / f"epoch_{epoch+1:03d}.pt")

            run_val = (epoch + 1) % val_every == 0 or epoch == 0
            if run_val:
                model.eval()
                val_total = 0.0
                preds, tgts, lines, tones = [], [], [], []
                with torch.no_grad():
                    for inputs, targets, target_edges in val_loader:
                        inputs = inputs.to(device); targets = targets.to(device)
                        target_edges = target_edges.to(device)
                        with autocast("cuda", enabled=use_amp):
                            out, line, tone = model(inputs)
                            val_total += _compute_loss(out, line, tone,
                                                       targets, target_edges).item() * inputs.size(0)
                        preds.append(out.float().cpu()); tgts.append(targets.float().cpu())
                        lines.append(line.float().cpu()); tones.append(tone.float().cpu())
                val_total /= n_val
                base_m = compute_metrics(torch.cat(preds), torch.cat(tgts))
                decomp_m = compute_decomposed_metrics(torch.cat(lines), torch.cat(tones),
                                                     torch.cat(tgts), model)
                v3_composite = composite_score_v3(base_m, decomp_m)
                with open(checkpoints_dir / f"epoch_{epoch+1:03d}_metrics.json", "w") as f:
                    json.dump({
                        "epoch": epoch+1, "train_loss": train_total, "val_loss": val_total,
                        "composite_v3": v3_composite,
                        "base": base_m.to_dict(), "decomposed": decomp_m.to_dict(),
                    }, f, indent=2, default=lambda x: float(x))
            else:
                val_total = best_val_loss
                v3_composite = best_composite

            lr = optimizer.param_groups[0]["lr"]
            val_str  = f"val={val_total:.6f}" if run_val else "val=skip"
            comp_str = f"comp={v3_composite:.4f}" if run_val else ""
            print(f"Epoch {epoch+1:3d}/{args.epochs}  "
                  f"train={train_total:.6f}  {val_str}  {comp_str}  lr={lr:.2e}", flush=True)

            if run_val and val_total < best_val_loss:
                best_val_loss = val_total
                _safe_save(model.state_dict(), args.output)
                print(f"  -> Saved best (val={val_total:.6f})", flush=True)
            if run_val and v3_composite > best_composite:
                best_composite = v3_composite
                path_best = Path(args.output).with_suffix('.best_composite.pt')
                _safe_save(model.state_dict(), path_best)
                print(f"  -> Best composite {v3_composite:.4f} -> {path_best}", flush=True)

            if sample_every > 0 and (epoch + 1) % sample_every == 0:
                model.eval()
                with torch.no_grad():
                    s_in, s_tgt, _ = next(iter(val_loader))
                    s_out, s_line, s_tone = model(s_in.to(device))
                    s_out, s_line, s_tone = s_out.cpu(), s_line.cpu(), s_tone.cpu()
                    n = min(4, s_in.size(0))
                    rows = []
                    for i in range(n):
                        inp_np  = (s_in[i].permute(1,2,0).numpy()*255).astype(np.uint8)
                        out_np  = (s_out[i].clamp(0,1).permute(1,2,0).numpy()*255).astype(np.uint8)
                        tgt_np  = (s_tgt[i].permute(1,2,0).numpy()*255).astype(np.uint8)
                        line_np = (s_line[i,0].clamp(0,1).numpy()*255).astype(np.uint8)
                        line_np = np.stack([line_np]*3, axis=-1)
                        tone_np = (s_tone[i,0].clamp(0,1).numpy()*255).astype(np.uint8)
                        tone_np = np.stack([tone_np]*3, axis=-1)
                        rows.append(np.concatenate([inp_np, out_np, tgt_np, line_np, tone_np], axis=1))
                    grid_bgr = cv2.cvtColor(np.concatenate(rows, axis=0), cv2.COLOR_RGB2BGR)
                    cv2.imwrite(str(samples_dir / f"epoch_{epoch+1:03d}.png"), grid_bgr)
    except KeyboardInterrupt:
        print("\nInterrupted. Saving current model...", flush=True)
        _safe_save(model.state_dict(), args.output)

    print(f"\nTraining complete. Best val={best_val_loss:.6f}, "
          f"Best composite={best_composite:.4f}", flush=True)
    print(f"Model saved to: {args.output}", flush=True)


def fine_tune_user_style_v6(args):
    """Fine-tune a V6 model's 9th user-style slot on a small personal dataset.

    Expects args.resume = path to a trained V6 checkpoint. All base weights frozen;
    only the new style token row + LoRA matrices + AdaLN affine are trained.
    Output is a small delta-checkpoint (~7 KB state_dict of trainable params),
    saved alongside the full state for easy reload.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if not args.resume:
        raise SystemExit("--resume <v6_checkpoint.pt> is required for user-style fine-tuning")

    train_dataset = MangaDataset(args.data_dir, size=args.size, augment=True)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True,
                              num_workers=min(2, os.cpu_count() or 1), pin_memory=True)
    print(f"User dataset: {len(train_dataset)} pairs")

    model = MangaNetV6().to(device)
    state = torch.load(args.resume, map_location=device, weights_only=True)
    state = MangaNetV6.remap_v5_keys(state)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        print(f"  missing={missing}, unexpected={unexpected}")

    init_from = getattr(args, "init_from_style", 0)
    new_idx = model.enable_user_style(init_from_style=init_from)
    print(f"User-style slot idx={new_idx} (init from style {init_from})")
    print(f"Trainable params: {model.trainable_params():,}")

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=1e-4)

    l1_loss = nn.L1Loss()
    for epoch in range(args.epochs):
        model.train()
        total = 0.0
        for inputs, targets, target_edges in train_loader:
            inputs = inputs.to(device); targets = targets.to(device)
            target_edges = target_edges.to(device)
            output, line_mask, tone_map = model(inputs, style_idx=new_idx)
            loss_l1 = _weighted_l1(output, targets, dark_boost=min(args.dark_boost, 1.5))
            pred_edges = _sobel_edges_batch(output)
            loss_edge = l1_loss(pred_edges, target_edges)
            loss = loss_l1 + args.edge_weight * loss_edge
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * inputs.size(0)
        print(f"Epoch {epoch+1}/{args.epochs}  loss={total/len(train_dataset):.6f}", flush=True)

    # Save full state + delta-only state (only trainable tensors)
    _safe_save(model.state_dict(), args.output)
    delta_state = {k: v for k, v in model.state_dict().items()
                   if any(k.endswith(t) for t in [
                       "style_tokens", "adaln.proj.lora_A", "adaln.proj.lora_B",
                       "adaln.norm.weight", "adaln.norm.bias"])}
    delta_path = Path(args.output).with_suffix(".user_delta.pt")
    _safe_save(delta_state, delta_path)
    print(f"Full model: {args.output}")
    print(f"User delta: {delta_path} ({sum(v.numel() for v in delta_state.values()):,} params)")


def main():
    parser = argparse.ArgumentParser(description="Train Lumina style models")
    parser.add_argument("--data-dir", required=True, help="Dataset root directory")
    parser.add_argument("--style", default=None,
                        help="Style to train (ascii/mosaic/stipple/hatching/contour/voronoi)")
    parser.add_argument("--model-type",
                        choices=["style", "chargrid", "pixelart",
                                 "manga-v3", "manga-v4", "manga-v5", "manga-v6",
                                 "manga-v6-user", "manga-v7", "manga-v7-mini"],
                        default="style",
                        help="Model type (manga-v7 = Swin attn, manga-v7-mini = ~34K compact)")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--loss", choices=["l1", "mse"], default="l1")
    parser.add_argument("--size", type=int, default=128,
                        help="Input image size (default: 128, recommended: 256)")
    parser.add_argument("--resume", default=None, help="Resume from checkpoint .pt")
    parser.add_argument("--edge-weight", type=float, default=0.8,
                        help="Edge loss weight for manga (default: 0.8)")
    parser.add_argument("--dark-boost", type=float, default=3.0,
                        help="Dark pixel weight boost in weighted L1 (default: 3.0)")
    parser.add_argument("--bin-weight", type=float, default=0.15,
                        help="Binarization loss weight (default: 0.15)")
    parser.add_argument("--sat-weight", type=float, default=0.1,
                        help="Saturation loss weight (default: 0.1)")
    parser.add_argument("--ffl-weight", type=float, default=0.05,
                        help="Focal frequency loss weight (default: 0.05)")
    parser.add_argument("--freeze-encoder", action="store_true",
                        help="Freeze encoder weights (head-only fine-tuning)")
    parser.add_argument("--sample-every", type=int, default=10,
                        help="Save visual samples every N epochs (0=off)")
    parser.add_argument("--checkpoint-every", type=int, default=0,
                        help="Save numbered checkpoint every N epochs (0=off)")
    parser.add_argument("--val-every", type=int, default=1,
                        help="Run validation every N epochs (default: 1, try 2-3 for speed)")
    parser.add_argument("--limit", type=int, default=0,
                        help="Limit dataset to N samples (0=all, for quick tests)")
    parser.add_argument("--output", required=True, help="Output .pt file path")
    # V6 distillation knobs
    parser.add_argument("--distill-vjepa", action="store_true",
                        help="V6 only: enable V-JEPA / DINOv2 feature distillation")
    parser.add_argument("--distill-backend", choices=["auto", "vjepa", "dinov2"],
                        default="auto",
                        help="V6 only: teacher backend preference (default: auto)")
    parser.add_argument("--distill-weight", type=float, default=0.1,
                        help="V6 only: weight for feature distillation loss (default: 0.1)")
    parser.add_argument("--init-from-style", type=int, default=0,
                        help="manga-v6-user only: base style index for user-style init (0-7)")
    parser.add_argument("--teacher", default=None,
                        help="manga-v7-mini only: path to trained V7 checkpoint to distill from")
    parser.add_argument("--student-resume", default=None,
                        help="manga-v7-mini only: resume a previous V7Mini checkpoint (student)")
    parser.add_argument("--augment-val", action="store_true",
                        help="Apply augmentations to val set too (required for self-reconstruction mode — otherwise val loss ≈ 0 when inputs/ and manga/ are the same files)")
    args = parser.parse_args()

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)

    if args.model_type == "manga-v6-user":
        fine_tune_user_style_v6(args)
    elif args.model_type == "manga-v7-mini":
        train_manga_v7_mini(args)
    elif args.model_type == "manga-v7":
        train_manga_v7(args)
    elif args.model_type == "manga-v6":
        train_manga_v6(args)
    elif args.model_type == "manga-v5":
        train_manga_v5(args)
    elif args.model_type == "manga-v4":
        train_manga_v4(args)
    elif args.model_type == "manga-v3":
        train_manga_v3(args)
    elif args.model_type == "pixelart":
        train_pixelart(args)
    elif args.model_type == "chargrid":
        train_chargrid(args)
    elif args.style:
        train_style(args)
    else:
        parser.error("--style is required for style model training")


if __name__ == "__main__":
    main()
