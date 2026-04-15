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
from torch.amp import autocast, GradScaler
from torch.utils.data import DataLoader, random_split

from dataset import LuminaDataset, CharGridDataset, PixelArtDataset, MangaDataset
from model import DSUNetSE, CharGridNet, PixelArtNet, MangaNet, MangaNetV2, MangaNetV3, MangaNetV4, count_params
from losses import sobel_edges_batch as _sobel_edges_batch
from losses import weighted_l1 as _weighted_l1
from losses import binarization_loss as _binarization_loss
from losses import saturation_loss as _saturation_loss
from losses import focal_frequency_loss as _focal_frequency_loss
from losses import line_supervision_loss as _line_supervision_loss
from losses import tone_smoothness_loss as _tone_smoothness_loss
from losses import white_area_loss as _white_area_loss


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
            torch.save(model.state_dict(), args.output)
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
            torch.save(model.state_dict(), args.output)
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
            torch.save(model.state_dict(), args.output)
            print(f"  -> Saved best model (val_loss={val_total:.6f})")
        else:
            stale += 1
            if stale >= patience:
                print(f"  Early stopping: no improvement for {patience} epochs")
                break

    print(f"\nTraining complete. Best val_loss: {best_val_loss:.6f}")
    print(f"Model saved to: {args.output}")


def train_manga(args):
    """Train MangaNet with weighted L1 + edge_loss."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    full_dataset = MangaDataset(args.data_dir, size=args.size)
    n_val = max(1, len(full_dataset) // 10)
    n_train = len(full_dataset) - n_val

    train_indices, val_indices = random_split(range(len(full_dataset)), [n_train, n_val])

    train_dataset = MangaDataset(args.data_dir, size=args.size, augment=True)
    val_dataset = MangaDataset(args.data_dir, size=args.size)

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

    model = MangaNet(out_channels=3).to(device)
    if args.resume:
        state = torch.load(args.resume, map_location=device, weights_only=True)
        missing, unexpected = model.load_state_dict(state, strict=False)
        print(f"Resumed from: {args.resume}")
        if missing:
            print(f"  New layers (random init): {missing}")
    # Freeze encoder for head-only fine-tuning
    if getattr(args, 'freeze_encoder', False):
        for name, param in model.named_parameters():
            if name.startswith(("enc1.", "enc2.", "enc3.")):
                param.requires_grad = False
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"Freeze encoder: {count_params(model):,} total, {trainable:,} trainable")
    else:
        print(f"Model params: {count_params(model):,}")

    # Samples directory for visual history
    samples_dir = None
    sample_every = getattr(args, 'sample_every', 0)
    if sample_every > 0:
        samples_dir = Path(args.output).parent / "samples"
        samples_dir.mkdir(parents=True, exist_ok=True)

    # Intermediate checkpoints
    checkpoint_every = getattr(args, 'checkpoint_every', 0)
    checkpoints_dir = None
    if checkpoint_every > 0:
        checkpoints_dir = Path(args.output).parent / "checkpoints"
        checkpoints_dir.mkdir(parents=True, exist_ok=True)

    l1_loss = nn.L1Loss()
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr, weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=30, T_mult=2
    )

    edge_weight = args.edge_weight
    bin_weight = args.bin_weight      # binarization loss
    sat_weight = args.sat_weight      # saturation loss (grayscale push)
    ffl_weight = args.ffl_weight      # focal frequency loss
    dark_boost = args.dark_boost

    # Mixed precision for ~1.5-2x speedup on T4/A100
    use_amp = device.type == "cuda"
    scaler = GradScaler("cuda", enabled=use_amp)

    best_val_loss = float("inf")
    patience = 40
    stale = 0
    val_every = getattr(args, 'val_every', 1)

    try:
        for epoch in range(args.epochs):
            model.train()
            train_total = 0.0
            for inputs, targets, target_edges in train_loader:
                inputs = inputs.to(device)
                targets = targets.to(device)
                target_edges = target_edges.to(device)

                with autocast("cuda", enabled=use_amp):
                    outputs = model(inputs)

                    loss_l1 = _weighted_l1(outputs, targets, dark_boost=dark_boost)

                    pred_edges = _sobel_edges_batch(outputs)
                    loss_edge = l1_loss(pred_edges, target_edges)

                    loss_bin = _binarization_loss(outputs)
                    loss_sat = _saturation_loss(outputs)
                    loss_ffl = _focal_frequency_loss(outputs, targets)

                    loss = (loss_l1
                            + edge_weight * loss_edge
                            + bin_weight * loss_bin
                            + sat_weight * loss_sat
                            + ffl_weight * loss_ffl)

                optimizer.zero_grad()
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

                train_total += loss.item() * inputs.size(0)

            train_total /= n_train
            scheduler.step()

            # Validation (skip some epochs for speed)
            run_val = (epoch + 1) % val_every == 0 or epoch == 0
            if run_val:
                model.eval()
                val_total = 0.0
                with torch.no_grad():
                    for inputs, targets, target_edges in val_loader:
                        inputs = inputs.to(device)
                        targets = targets.to(device)
                        target_edges = target_edges.to(device)

                        with autocast("cuda", enabled=use_amp):
                            outputs = model(inputs)
                            loss_l1 = _weighted_l1(outputs, targets, dark_boost=dark_boost)
                            pred_edges = _sobel_edges_batch(outputs)
                            loss_edge = l1_loss(pred_edges, target_edges)
                            loss_bin = _binarization_loss(outputs)
                            loss_sat = _saturation_loss(outputs)
                            loss_ffl = _focal_frequency_loss(outputs, targets)
                        val_total += (loss_l1.item()
                                      + edge_weight * loss_edge.item()
                                      + bin_weight * loss_bin.item()
                                      + sat_weight * loss_sat.item()
                                      + ffl_weight * loss_ffl.item()) * inputs.size(0)

                val_total /= n_val
            else:
                val_total = best_val_loss  # placeholder

            lr = optimizer.param_groups[0]["lr"]
            val_str = f"val_loss={val_total:.6f}" if run_val else "val=skip"
            print(f"Epoch {epoch+1:3d}/{args.epochs}  "
                  f"train_loss={train_total:.6f}  {val_str}  lr={lr:.2e}", flush=True)

            if run_val and val_total < best_val_loss:
                best_val_loss = val_total
                stale = 0
                torch.save(model.state_dict(), args.output)
                print(f"  -> Saved best model (val_loss={val_total:.6f})", flush=True)
            elif run_val:
                stale += 1
                if stale >= patience:
                    print(f"  Early stopping: no improvement for {patience} epochs", flush=True)
                    break

            # Save numbered checkpoint
            if checkpoints_dir and checkpoint_every > 0 and (epoch + 1) % checkpoint_every == 0:
                cp_path = checkpoints_dir / f"epoch_{epoch+1:03d}.pt"
                torch.save(model.state_dict(), cp_path)
                print(f"  -> Checkpoint: {cp_path}", flush=True)

            # Save visual samples: [input | prediction | target]
            if samples_dir and sample_every > 0 and (epoch + 1) % sample_every == 0:
                model.eval()
                with torch.no_grad():
                    sample_in, sample_tgt, _ = next(iter(val_loader))
                    sample_out = model(sample_in.to(device)).cpu()
                    n_show = min(4, sample_in.size(0))

                    def _render_grid(predictions):
                        rows = []
                        for i in range(n_show):
                            inp_np = (sample_in[i].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
                            out_np = (predictions[i].clamp(0, 1).permute(1, 2, 0).numpy() * 255).astype(np.uint8)
                            tgt_np = (sample_tgt[i].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
                            rows.append(np.concatenate([inp_np, out_np, tgt_np], axis=1))
                        grid = np.concatenate(rows, axis=0)
                        return cv2.cvtColor(grid, cv2.COLOR_RGB2BGR)

                    # Current epoch (fixed)
                    cv2.imwrite(str(samples_dir / f"epoch_{epoch+1:03d}.png"), _render_grid(sample_out))
                    print(f"  -> Sample: {samples_dir}/epoch_{epoch+1:03d}.png", flush=True)

                    # Random past checkpoint for comparison
                    if checkpoints_dir and checkpoints_dir.exists():
                        import random as _rnd
                        cps = sorted(checkpoints_dir.glob("epoch_*.pt"))
                        if cps:
                            rnd_cp = _rnd.choice(cps)
                            rnd_state = torch.load(rnd_cp, map_location=device, weights_only=True)
                            orig_state = {k: v.clone() for k, v in model.state_dict().items()}
                            model.load_state_dict(rnd_state)
                            rnd_out = model(sample_in.to(device)).cpu()
                            model.load_state_dict(orig_state)
                            rnd_name = rnd_cp.stem  # e.g. "epoch_012"
                            cv2.imwrite(str(samples_dir / f"random_{rnd_name}.png"), _render_grid(rnd_out))
                            print(f"  -> Random sample ({rnd_name}): {samples_dir}/random_{rnd_name}.png", flush=True)

    except KeyboardInterrupt:
        print(f"\n\nInterrupted at epoch {epoch+1}. Saving current model...", flush=True)
        torch.save(model.state_dict(), args.output)
        print(f"Model saved to: {args.output}", flush=True)

    print(f"\nTraining complete. Best val_loss: {best_val_loss:.6f}", flush=True)
    print(f"Model saved to: {args.output}", flush=True)


def train_manga_v2(args):
    """Train MangaNetV2 with decomposed head + SFT + texture injection."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    from tqdm import tqdm
    import random as _rnd
    from torch.utils.data import Subset

    full_dataset = MangaDataset(args.data_dir, size=args.size)
    full_size = len(full_dataset)
    limit = getattr(args, 'limit', 0)
    resample = limit > 0 and limit < full_size

    train_dataset = MangaDataset(args.data_dir, size=args.size, augment=True)
    val_dataset = MangaDataset(args.data_dir, size=args.size)

    def _make_loaders():
        """Build train/val loaders, re-sampling if --limit is set."""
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

    model = MangaNetV2().to(device)
    if args.resume:
        state = torch.load(args.resume, map_location=device, weights_only=True)
        missing, unexpected = model.load_state_dict(state, strict=False)
        print(f"Resumed from: {args.resume}")
        if missing:
            print(f"  New layers (random init): {missing}")
    print(f"Model params: {count_params(model):,}")

    # Samples directory
    samples_dir = None
    sample_every = getattr(args, 'sample_every', 0)
    if sample_every > 0:
        samples_dir = Path(args.output).parent / "samples_v2"
        samples_dir.mkdir(parents=True, exist_ok=True)

    # Checkpoints
    checkpoint_every = getattr(args, 'checkpoint_every', 0)
    checkpoints_dir = None
    if checkpoint_every > 0:
        checkpoints_dir = Path(args.output).parent / "checkpoints_v2"
        checkpoints_dir.mkdir(parents=True, exist_ok=True)

    l1_loss = nn.L1Loss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=30, T_mult=2
    )

    edge_weight = args.edge_weight
    bin_weight = args.bin_weight
    ffl_weight = args.ffl_weight
    dark_boost = args.dark_boost
    line_sup_weight = 0.3
    tone_smooth_weight = 0.05

    use_amp = device.type == "cuda"
    scaler = GradScaler("cuda", enabled=use_amp)

    best_val_loss = float("inf")
    patience = 40
    stale = 0
    val_every = getattr(args, 'val_every', 1)

    try:
        for epoch in range(args.epochs):
            # Re-sample dataset each epoch if --limit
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
                    loss_ffl = _focal_frequency_loss(output, targets)

                    loss = (loss_l1
                            + edge_weight * loss_edge
                            + bin_weight * loss_bin
                            + line_sup_weight * loss_line_sup
                            + tone_smooth_weight * loss_tone_smooth
                            + ffl_weight * loss_ffl)

                optimizer.zero_grad()
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

                train_total += loss.item() * inputs.size(0)
                pbar.set_postfix(loss=f"{loss.item():.4f}")
            pbar.close()

            train_total /= n_train
            scheduler.step()

            # Validation
            run_val = (epoch + 1) % val_every == 0 or epoch == 0
            if run_val:
                model.eval()
                val_total = 0.0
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
                            loss_ffl = _focal_frequency_loss(output, targets)
                        val_total += (loss_l1.item()
                                      + edge_weight * loss_edge.item()
                                      + bin_weight * loss_bin.item()
                                      + line_sup_weight * loss_line_sup.item()
                                      + tone_smooth_weight * loss_tone_smooth.item()
                                      + ffl_weight * loss_ffl.item()) * inputs.size(0)

                val_total /= n_val
            else:
                val_total = best_val_loss

            lr = optimizer.param_groups[0]["lr"]
            val_str = f"val_loss={val_total:.6f}" if run_val else "val=skip"
            print(f"Epoch {epoch+1:3d}/{args.epochs}  "
                  f"train_loss={train_total:.6f}  {val_str}  lr={lr:.2e}", flush=True)

            if run_val and val_total < best_val_loss:
                best_val_loss = val_total
                stale = 0
                torch.save(model.state_dict(), args.output)
                print(f"  -> Saved best model (val_loss={val_total:.6f})", flush=True)
            elif run_val:
                stale += 1
                if stale >= patience:
                    print(f"  Early stopping: no improvement for {patience} epochs", flush=True)
                    break

            # Checkpoints
            if checkpoints_dir and checkpoint_every > 0 and (epoch + 1) % checkpoint_every == 0:
                cp_path = checkpoints_dir / f"epoch_{epoch+1:03d}.pt"
                torch.save(model.state_dict(), cp_path)
                print(f"  -> Checkpoint: {cp_path}", flush=True)

            # Visual samples: input | prediction | target + line_mask + tone_map
            if samples_dir and sample_every > 0 and (epoch + 1) % sample_every == 0:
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
                        # Line mask → 3ch grayscale
                        line_np = (sample_line[i, 0].clamp(0, 1).numpy() * 255).astype(np.uint8)
                        line_np = np.stack([line_np] * 3, axis=-1)
                        # Tone map → 3ch grayscale
                        tone_np = (sample_tone[i, 0].clamp(0, 1).numpy() * 255).astype(np.uint8)
                        tone_np = np.stack([tone_np] * 3, axis=-1)
                        rows.append(np.concatenate([inp_np, out_np, tgt_np, line_np, tone_np], axis=1))
                    grid = np.concatenate(rows, axis=0)
                    grid_bgr = cv2.cvtColor(grid, cv2.COLOR_RGB2BGR)
                    cv2.imwrite(str(samples_dir / f"epoch_{epoch+1:03d}.png"), grid_bgr)
                    print(f"  -> Sample: {samples_dir}/epoch_{epoch+1:03d}.png", flush=True)

    except KeyboardInterrupt:
        print(f"\n\nInterrupted at epoch {epoch+1}. Saving current model...", flush=True)
        torch.save(model.state_dict(), args.output)
        print(f"Model saved to: {args.output}", flush=True)

    print(f"\nTraining complete. Best val_loss: {best_val_loss:.6f}", flush=True)
    print(f"Model saved to: {args.output}", flush=True)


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
    val_dataset = MangaDataset(args.data_dir, size=args.size)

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
    line_sup_weight = 0.3
    tone_smooth_weight = 0.15   # 3x V2 — cleaner tone
    white_area_weight = 0.2     # clean white areas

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

                    loss = (loss_l1
                            + edge_weight * loss_edge
                            + bin_weight * loss_bin
                            + line_sup_weight * loss_line_sup
                            + tone_smooth_weight * loss_tone_smooth
                            + white_area_weight * loss_white
                            + ffl_weight * loss_ffl)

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
            torch.save(model.state_dict(), cp_path)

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
                torch.save(model.state_dict(), args.output)
                print(f"  -> Saved best model (val_loss={val_total:.6f})", flush=True)
            elif run_val:
                stale += 1
                if stale >= patience:
                    print(f"  Early stopping: no improvement for {patience} epochs", flush=True)
                    break

            if run_val and v3_composite > best_composite:
                best_composite = v3_composite
                best_comp_path = Path(args.output).with_suffix('.best_composite.pt')
                torch.save(model.state_dict(), best_comp_path)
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
        torch.save(model.state_dict(), args.output)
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
    val_dataset = MangaDataset(args.data_dir, size=args.size)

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
    line_sup_weight = 0.3
    tone_smooth_weight = 0.15
    white_area_weight = 0.2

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

                    loss = (loss_l1
                            + edge_weight * loss_edge
                            + bin_weight * loss_bin
                            + line_sup_weight * loss_line_sup
                            + tone_smooth_weight * loss_tone_smooth
                            + white_area_weight * loss_white
                            + ffl_weight * loss_ffl)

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
            torch.save(model.state_dict(), cp_path)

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
                torch.save(model.state_dict(), args.output)
                print(f"  -> Saved best model (val_loss={val_total:.6f})", flush=True)
            elif run_val:
                stale += 1
                if stale >= patience:
                    print(f"  Early stopping: no improvement for {patience} epochs", flush=True)
                    break

            if run_val and v3_composite > best_composite:
                best_composite = v3_composite
                best_comp_path = Path(args.output).with_suffix('.best_composite.pt')
                torch.save(model.state_dict(), best_comp_path)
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
        torch.save(model.state_dict(), args.output)
        print(f"Model saved to: {args.output}", flush=True)

    print(f"\nTraining complete. Best val_loss: {best_val_loss:.6f}, Best composite: {best_composite:.4f}", flush=True)
    print(f"Model saved to: {args.output}", flush=True)
    print(f"Checkpoints: {checkpoints_dir}/", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Train Lumina style models")
    parser.add_argument("--data-dir", required=True, help="Dataset root directory")
    parser.add_argument("--style", default=None,
                        help="Style to train (ascii/mosaic/stipple/hatching/contour/voronoi)")
    parser.add_argument("--model-type", choices=["style", "chargrid", "pixelart", "manga", "manga-v2", "manga-v3", "manga-v4"], default="style",
                        help="Model type: style, chargrid, pixelart, manga, manga-v2, manga-v3, or manga-v4")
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
    args = parser.parse_args()

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)

    if args.model_type == "manga-v4":
        train_manga_v4(args)
    elif args.model_type == "manga-v3":
        train_manga_v3(args)
    elif args.model_type == "manga-v2":
        train_manga_v2(args)
    elif args.model_type == "manga":
        train_manga(args)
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
