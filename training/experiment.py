"""Ablation experiment engine for MangaNet training.

Runs 12 sequential experiments with different loss/technique combinations,
evaluates with thorough metrics, and picks the best configuration.

Usage:
    # Prepare mini-dataset (10 filtered pairs)
    python experiment.py --data-dir data/manga --prepare-mini 10

    # Run all experiments (width=0.5 by default, ~36K params)
    python experiment.py --data-dir data/manga_mini --epochs 30 --skip-vgg

    # Run with VGG (if cached)
    python experiment.py --data-dir data/manga_mini --epochs 30

    # Single experiment
    python experiment.py --data-dir data/manga_mini --epochs 5 --run 01_baseline
"""

import argparse
import copy
import json
import random
import shutil
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset, random_split

from dataset import MangaDataset
from model import MangaNet, MangaNetV3, count_params
from losses import (
    sobel_edges_batch, weighted_l1, fft_loss, highfreq_loss,
    charbonnier_loss, weighted_charbonnier, focal_frequency_loss,
    binarization_loss, line_supervision_loss, tone_smoothness_loss,
    white_area_loss, VGGPerceptualLoss,
)
from metrics import (
    MangaMetrics, DecomposedMetrics,
    compute_metrics, compute_decomposed_metrics, composite_score_v3,
    format_metrics_row, format_decomposed_row,
)


# --- Device profiles ---

PROFILES = {
    "colab_t4": {
        "batch_size": 8,
        "use_amp": True,
        "num_workers": 2,
        "pin_memory": True,
    },
    "colab_a100": {
        "batch_size": 16,
        "use_amp": True,
        "num_workers": 4,
        "pin_memory": True,
    },
    "cpu": {
        "batch_size": 4,
        "use_amp": False,
        "num_workers": 0,
        "pin_memory": False,
    },
}


def detect_profile() -> str:
    if not torch.cuda.is_available():
        return "cpu"
    name = torch.cuda.get_device_name(0).lower()
    if "a100" in name:
        return "colab_a100"
    return "colab_t4"


# --- EMA ---

class EMA:
    """Exponential Moving Average of model parameters."""

    def __init__(self, model: nn.Module, decay: float = 0.995):
        self.decay = decay
        self.shadow = {k: v.clone().detach() for k, v in model.state_dict().items()}
        self.backup = {}

    def update(self, model: nn.Module) -> None:
        for k, v in model.state_dict().items():
            if v.is_floating_point():
                self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1 - self.decay)
            else:
                self.shadow[k].copy_(v)

    def apply_shadow(self, model: nn.Module) -> None:
        self.backup = {k: v.clone() for k, v in model.state_dict().items()}
        model.load_state_dict(self.shadow)

    def restore(self, model: nn.Module) -> None:
        model.load_state_dict(self.backup)
        self.backup = {}


# --- Experiment config ---

@dataclass
class ExperimentConfig:
    name: str = "baseline"
    # Model
    model_type: str = "manga"           # "manga" (V1) or "manga-v3"
    model_width: float = 0.5           # 0.5 = ~36K params (fast), 1.0 = ~141K (full) — V1 only
    # Loss
    pixel_loss: str = "weighted_l1"     # "weighted_l1" | "charbonnier" | "weighted_charbonnier"
    dark_boost: float = 3.0
    edge_weight: float = 0.8
    fft_weight: float = 0.05
    hf_weight: float = 0.15
    use_focal_fft: bool = False
    use_perceptual: bool = False
    perceptual_weight: float = 0.3
    # V3-specific loss weights
    bin_weight: float = 0.3
    line_sup_weight: float = 0.3
    tone_smooth_weight: float = 0.15
    white_area_weight: float = 0.2
    # Training
    epochs: int = 30
    lr: float = 1e-3
    use_ema: bool = False
    ema_decay: float = 0.995
    use_progressive: bool = False  # 64→128→256


@dataclass
class ExperimentResult:
    config: dict = field(default_factory=dict)
    metrics: dict = field(default_factory=dict)
    best_val_loss: float = float("inf")
    time_seconds: float = 0.0


# --- 12 experiment definitions ---

def get_experiments() -> list[ExperimentConfig]:
    """Return all 12 ablation experiments."""
    return [
        # Phase 1 — Baseline
        ExperimentConfig(
            name="01_baseline",
            pixel_loss="weighted_l1",
            dark_boost=1.2,
            edge_weight=0.8,
            fft_weight=0.05,
            hf_weight=0.15,
        ),

        # Phase 2 — Loss ablation (one change each)
        ExperimentConfig(
            name="02_dark_boost_3",
            pixel_loss="weighted_l1",
            dark_boost=3.0,
        ),
        ExperimentConfig(
            name="03_charb",
            pixel_loss="weighted_charbonnier",
            dark_boost=3.0,
        ),
        ExperimentConfig(
            name="04_focal_fft",
            dark_boost=3.0,
            use_focal_fft=True,
        ),
        ExperimentConfig(
            name="05_perceptual",
            dark_boost=3.0,
            use_perceptual=True,
            perceptual_weight=0.3,
        ),
        ExperimentConfig(
            name="06_edge_1.2",
            dark_boost=3.0,
            edge_weight=1.2,
        ),

        # Phase 3 — Training technique ablation
        ExperimentConfig(
            name="07_ema",
            dark_boost=3.0,
            use_ema=True,
            ema_decay=0.995,
        ),
        ExperimentConfig(
            name="08_progressive",
            dark_boost=3.0,
            use_progressive=True,
        ),
        ExperimentConfig(
            name="09_lr_low",
            dark_boost=3.0,
            lr=5e-4,
        ),

        # Phase 4 — Combinations (placeholders, filled after Phase 2-3)
        ExperimentConfig(name="10_best_losses", dark_boost=3.0),
        ExperimentConfig(name="11_best_all", dark_boost=3.0),
        ExperimentConfig(name="12_tuned", dark_boost=3.0),
    ]


def get_v3_experiments() -> list[ExperimentConfig]:
    """V3-specific ablation experiments for DecomposedHead tuning."""
    def _v3(**kw) -> ExperimentConfig:
        defaults = dict(model_type="manga-v3", dark_boost=3.0, edge_weight=0.8)
        defaults.update(kw)
        return ExperimentConfig(**defaults)

    return [
        _v3(name="v3_01_baseline"),
        _v3(name="v3_02_bin_05", bin_weight=0.5),
        _v3(name="v3_03_bin_01", bin_weight=0.1),
        _v3(name="v3_04_tone_smooth_03", tone_smooth_weight=0.3),
        _v3(name="v3_05_tone_smooth_005", tone_smooth_weight=0.05),
        _v3(name="v3_06_white_04", white_area_weight=0.4),
        _v3(name="v3_07_line_sup_05", line_sup_weight=0.5),
        _v3(name="v3_08_dark_boost_5", dark_boost=5.0),
        _v3(name="v3_09_focal_fft", use_focal_fft=True),
        _v3(name="v3_10_lr_5e4", lr=5e-4),
        _v3(name="v3_11_ema", use_ema=True),
        _v3(name="v3_12_best"),  # placeholder, filled after analysis
    ]


def build_phase4(results: dict[str, ExperimentResult]) -> list[ExperimentConfig]:
    """Build Phase 4 configs from Phase 2-3 winners."""
    baseline_score = results.get("01_baseline", ExperimentResult()).metrics.get("composite_score", 0)

    # Find best loss from Phase 2
    loss_exps = ["02_dark_boost_3", "03_charb", "04_focal_fft", "05_perceptual", "06_edge_1.2"]
    best_loss_name = "02_dark_boost_3"
    best_loss_score = 0.0
    for name in loss_exps:
        if name in results:
            sc = results[name].metrics.get("composite_score", 0)
            if sc > best_loss_score:
                best_loss_score = sc
                best_loss_name = name

    # Find best technique from Phase 3
    tech_exps = ["07_ema", "08_progressive", "09_lr_low"]
    best_tech_name = "07_ema"
    best_tech_score = 0.0
    for name in tech_exps:
        if name in results:
            sc = results[name].metrics.get("composite_score", 0)
            if sc > best_tech_score:
                best_tech_score = sc
                best_tech_name = name

    # Gather winning settings
    best_loss_cfg = results[best_loss_name].config if best_loss_name in results else {}
    best_tech_cfg = results[best_tech_name].config if best_tech_name in results else {}

    # 10: best losses combined
    cfg10 = ExperimentConfig(name="10_best_losses", dark_boost=3.0)
    cfg10.pixel_loss = best_loss_cfg.get("pixel_loss", "weighted_l1")
    cfg10.use_focal_fft = best_loss_cfg.get("use_focal_fft", False)
    cfg10.use_perceptual = best_loss_cfg.get("use_perceptual", False)
    cfg10.perceptual_weight = best_loss_cfg.get("perceptual_weight", 0.3)
    cfg10.edge_weight = best_loss_cfg.get("edge_weight", 0.8)
    # Also add any runner-up improvements
    for name in loss_exps:
        if name == best_loss_name or name not in results:
            continue
        sc = results[name].metrics.get("composite_score", 0)
        if sc > baseline_score:
            c = results[name].config
            if c.get("use_focal_fft"):
                cfg10.use_focal_fft = True
            if c.get("use_perceptual"):
                cfg10.use_perceptual = True
                cfg10.perceptual_weight = c.get("perceptual_weight", 0.3)

    # 11: best losses + best technique
    cfg11 = ExperimentConfig(name="11_best_all")
    for k, v in asdict(cfg10).items():
        if k != "name":
            setattr(cfg11, k, v)
    cfg11.name = "11_best_all"
    cfg11.use_ema = best_tech_cfg.get("use_ema", False)
    cfg11.ema_decay = best_tech_cfg.get("ema_decay", 0.995)
    cfg11.use_progressive = best_tech_cfg.get("use_progressive", False)
    cfg11.lr = best_tech_cfg.get("lr", 1e-3)

    # 12: tuned — cfg11 with full-width model and adjusted weights
    cfg12 = ExperimentConfig(name="12_tuned")
    for k, v in asdict(cfg11).items():
        if k != "name":
            setattr(cfg12, k, v)
    cfg12.name = "12_tuned"
    cfg12.model_width = 1.0  # Full model for final validation
    # Slight adjustments based on observations
    cfg12.edge_weight = min(1.5, cfg11.edge_weight * 1.2)
    cfg12.hf_weight = 0.2
    cfg12.fft_weight = 0.08

    return [cfg10, cfg11, cfg12]


# --- Training loop ---

def train_experiment(
    config: ExperimentConfig,
    data_dir: str,
    limit: int | None = None,
    profile: str = "cpu",
    output_dir: Path = Path("experiments"),
    skip_vgg: bool = False,
) -> ExperimentResult:
    """Train a single experiment and return results."""
    t0 = time.time()
    device = torch.device("cuda" if profile != "cpu" and torch.cuda.is_available() else "cpu")
    prof = PROFILES[profile]
    batch_size = prof["batch_size"]
    use_amp = prof["use_amp"] and device.type == "cuda"
    num_workers = prof["num_workers"]
    pin_memory = prof["pin_memory"]

    print(f"\n{'='*60}")
    print(f"  Experiment: {config.name}")
    print(f"  Device: {device} | Profile: {profile} | AMP: {use_amp}")
    print(f"  Model width: {config.model_width} ", end="")
    print(f"{'='*60}")

    # Progressive training phases
    if config.use_progressive and config.epochs >= 6:
        e1 = config.epochs // 3
        e2 = config.epochs // 3
        e3 = config.epochs - e1 - e2
        phases = [(64, e1), (128, e2), (256, e3)]
    else:
        phases = [(256, config.epochs)]

    is_v3 = config.model_type == "manga-v3"
    if is_v3:
        model = MangaNetV3().to(device)
        print(f"  MangaNetV3 params: {count_params(model):,}")
    else:
        model = MangaNet(out_channels=3, width=config.model_width).to(device)
        print(f"  MangaNet (w={config.model_width}) params: {count_params(model):,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=1e-4)

    total_epochs = config.epochs
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=max(1, total_epochs // 3), T_mult=2
    )

    ema = EMA(model, config.ema_decay) if config.use_ema else None

    # VGG perceptual loss setup
    vgg_loss = None
    if config.use_perceptual:
        if skip_vgg:
            print("  Skipping VGG perceptual loss (--skip-vgg)")
            config = copy.copy(config)
            config.use_perceptual = False
        else:
            vgg_cache = Path.home() / ".cache/torch/hub/checkpoints/vgg16-397923af.pth"
            if not vgg_cache.exists():
                print(f"  VGG weights not cached ({vgg_cache}), skipping perceptual loss")
                print("  Download manually or run without --skip-vgg to auto-download")
                config = copy.copy(config)
                config.use_perceptual = False
            else:
                vgg_loss = VGGPerceptualLoss(device=device)

    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    l1_loss_fn = nn.L1Loss()
    best_val_loss = float("inf")
    best_state = None
    global_epoch = 0

    # Per-sample index tracking for VGG cache
    train_indices_list = None
    val_indices_list = None

    for size, phase_epochs in phases:
        if config.use_progressive:
            print(f"  Phase: {size}x{size} for {phase_epochs} epochs")

        dataset = MangaDataset(data_dir, size=size, augment=True)
        val_dataset = MangaDataset(data_dir, size=size, augment=False)

        n_total = len(dataset)
        if limit and limit < n_total:
            rng = random.Random(42)
            indices = sorted(rng.sample(range(n_total), limit))
            dataset = Subset(dataset, indices)
            val_dataset = Subset(val_dataset, indices)
            n_total = limit

        n_val = max(1, n_total // 5)  # 80/20 split
        n_train = n_total - n_val

        train_idx, val_idx = random_split(range(n_total), [n_train, n_val])
        train_set = Subset(dataset, train_idx.indices)
        val_set = Subset(val_dataset, val_idx.indices)

        train_indices_list = train_idx.indices
        val_indices_list = val_idx.indices

        train_loader = DataLoader(
            train_set, batch_size=batch_size, shuffle=True,
            num_workers=num_workers, pin_memory=pin_memory,
        )
        val_loader = DataLoader(
            val_set, batch_size=batch_size, shuffle=False,
            num_workers=num_workers, pin_memory=pin_memory,
        )

        # Ensure VGG is loaded (precompute not used — forward computes on the fly)
        if vgg_loss is not None:
            print("  Loading VGG features extractor...")
            vgg_loss._ensure_vgg(device)
            if not vgg_loss._disabled:
                print("  VGG ready.")

        for epoch in range(phase_epochs):
            # Train
            model.train()
            train_total = 0.0
            for inputs, targets, target_edges in train_loader:
                inputs = inputs.to(device)
                targets = targets.to(device)
                target_edges = target_edges.to(device)

                with torch.amp.autocast("cuda", enabled=use_amp):
                    if is_v3:
                        outputs, line_mask, tone_map = model(inputs)
                    else:
                        outputs = model(inputs)

                    # Pixel loss
                    if config.pixel_loss == "weighted_l1":
                        loss_px = weighted_l1(outputs, targets, config.dark_boost)
                    elif config.pixel_loss == "charbonnier":
                        loss_px = charbonnier_loss(outputs, targets)
                    elif config.pixel_loss == "weighted_charbonnier":
                        loss_px = weighted_charbonnier(outputs, targets, config.dark_boost)
                    else:
                        loss_px = weighted_l1(outputs, targets, config.dark_boost)

                    # Edge loss
                    pred_edges = sobel_edges_batch(outputs)
                    loss_edge = l1_loss_fn(pred_edges, target_edges)

                    # FFT loss
                    if config.use_focal_fft:
                        loss_fft = focal_frequency_loss(outputs, targets)
                    else:
                        loss_fft = fft_loss(outputs, targets)

                    # HF loss
                    loss_hf = highfreq_loss(outputs, targets)

                    loss = (loss_px
                            + config.edge_weight * loss_edge
                            + config.fft_weight * loss_fft
                            + config.hf_weight * loss_hf)

                    # V3-specific losses
                    if is_v3:
                        loss_bin = binarization_loss(line_mask.expand(-1, 3, -1, -1))
                        loss_line_sup = line_supervision_loss(line_mask, target_edges)
                        loss_tone_smooth = tone_smoothness_loss(tone_map, line_mask)
                        loss_white = white_area_loss(tone_map, targets)
                        loss = (loss
                                + config.bin_weight * loss_bin
                                + config.line_sup_weight * loss_line_sup
                                + config.tone_smooth_weight * loss_tone_smooth
                                + config.white_area_weight * loss_white)

                    # Perceptual loss
                    if vgg_loss is not None:
                        loss_percep = vgg_loss(outputs, targets)
                        loss = loss + config.perceptual_weight * loss_percep

                optimizer.zero_grad()
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

                if ema:
                    ema.update(model)

                train_total += loss.item() * inputs.size(0)

            train_total /= n_train
            scheduler.step()

            # Validate
            if ema:
                ema.apply_shadow(model)

            model.eval()
            val_total = 0.0
            with torch.no_grad():
                for inputs, targets, target_edges in val_loader:
                    inputs = inputs.to(device)
                    targets = targets.to(device)
                    target_edges = target_edges.to(device)

                    with torch.amp.autocast("cuda", enabled=use_amp):
                        if is_v3:
                            outputs, line_mask, tone_map = model(inputs)
                        else:
                            outputs = model(inputs)
                        loss_px = weighted_l1(outputs, targets, config.dark_boost)
                        pred_edges = sobel_edges_batch(outputs)
                        loss_edge = l1_loss_fn(pred_edges, target_edges)
                        loss_fft = fft_loss(outputs, targets)
                        loss_hf = highfreq_loss(outputs, targets)

                    batch_loss = (loss_px.item()
                                  + config.edge_weight * loss_edge.item()
                                  + config.fft_weight * loss_fft.item()
                                  + config.hf_weight * loss_hf.item())
                    if is_v3:
                        batch_loss += (config.bin_weight * binarization_loss(line_mask.expand(-1, 3, -1, -1)).item()
                                       + config.line_sup_weight * line_supervision_loss(line_mask, target_edges).item()
                                       + config.tone_smooth_weight * tone_smoothness_loss(tone_map, line_mask).item()
                                       + config.white_area_weight * white_area_loss(tone_map, targets).item())
                    val_total += batch_loss * inputs.size(0)

            val_total /= n_val

            if ema:
                ema.restore(model)

            global_epoch += 1
            lr = optimizer.param_groups[0]["lr"]
            marker = ""
            if val_total < best_val_loss:
                best_val_loss = val_total
                if ema:
                    ema.apply_shadow(model)
                best_state = copy.deepcopy(model.state_dict())
                if ema:
                    ema.restore(model)
                marker = " *"

            print(f"  [{global_epoch:3d}/{total_epochs}] "
                  f"train={train_total:.5f}  val={val_total:.5f}  lr={lr:.2e}{marker}",
                  flush=True)

    # Final evaluation with best model
    if best_state:
        model.load_state_dict(best_state)

    model.eval()
    # Collect predictions on val set at 256
    final_dataset = MangaDataset(data_dir, size=256, augment=False)
    if limit and limit < len(final_dataset):
        rng = random.Random(42)
        final_indices = sorted(rng.sample(range(len(final_dataset)), limit))
        final_dataset = Subset(final_dataset, final_indices)
    n_total = len(final_dataset)
    n_val = max(1, n_total // 5)
    n_train = n_total - n_val
    _, val_idx = random_split(range(n_total), [n_train, n_val])
    val_set = Subset(final_dataset, val_idx.indices)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)

    all_preds = []
    all_targets = []
    all_lines = []
    all_tones = []
    with torch.no_grad():
        for inputs, targets, _ in val_loader:
            inputs = inputs.to(device)
            if is_v3:
                outputs, line_mask, tone_map = model(inputs)
                all_lines.append(line_mask.float().cpu())
                all_tones.append(tone_map.float().cpu())
            else:
                outputs = model(inputs)
            all_preds.append(outputs.float().cpu())
            all_targets.append(targets)

    preds_cat = torch.cat(all_preds, dim=0)
    targets_cat = torch.cat(all_targets, dim=0)
    metrics = compute_metrics(preds_cat, targets_cat)

    elapsed = time.time() - t0
    print(f"\n  {format_metrics_row(config.name, metrics, elapsed)}")

    # V3: decomposed metrics + composite_v3
    decomp_metrics = None
    v3_composite = None
    if is_v3 and all_lines:
        lines_cat = torch.cat(all_lines, dim=0)
        tones_cat = torch.cat(all_tones, dim=0)
        decomp_metrics = compute_decomposed_metrics(lines_cat, tones_cat, targets_cat, model)
        v3_composite = composite_score_v3(metrics, decomp_metrics)
        print(f"  {format_decomposed_row(config.name, decomp_metrics)}")
        print(f"  composite_v3={v3_composite:.4f}")

    # Save best model
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / f"{config.name}.pt"
    torch.save(best_state or model.state_dict(), model_path)

    result_metrics = metrics.to_dict()
    if decomp_metrics is not None:
        result_metrics["decomposed"] = decomp_metrics.to_dict()
    if v3_composite is not None:
        result_metrics["composite_v3"] = v3_composite

    return ExperimentResult(
        config=asdict(config),
        metrics=result_metrics,
        best_val_loss=best_val_loss,
        time_seconds=elapsed,
    )


# --- Main ---

def run_all(args):
    profile = args.profile or detect_profile()
    model_type = getattr(args, 'model_type', 'manga')
    print(f"Device profile: {profile}")
    print(f"Model type: {model_type}")
    print(f"Data dir: {args.data_dir}")
    print(f"Limit: {args.limit or 'all'}")
    print(f"Epochs: {args.epochs}")
    print(f"Skip VGG: {args.skip_vgg}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if model_type == "manga-v3":
        experiments = get_v3_experiments()
    else:
        experiments = get_experiments()

    # Override epochs
    for exp in experiments:
        exp.epochs = args.epochs

    results: dict[str, ExperimentResult] = {}

    # Filter if --run specified
    if args.run:
        run_names = [r.strip() for r in args.run.split(",")]
        experiments = [e for e in experiments if e.name in run_names]
        if not experiments:
            print(f"No experiments matching: {args.run}")
            return

    # Skip VGG-dependent experiments if requested
    if args.skip_vgg:
        experiments = [e for e in experiments if not e.use_perceptual]
        print(f"Skipped VGG-dependent experiments (--skip-vgg)")

    # Phase 1-3
    phase123 = [e for e in experiments if not e.name.startswith(("10_", "11_", "12_"))]
    phase4_requested = [e for e in experiments if e.name.startswith(("10_", "11_", "12_"))]

    for exp in phase123:
        result = train_experiment(
            exp, args.data_dir, limit=args.limit,
            profile=profile, output_dir=output_dir,
            skip_vgg=args.skip_vgg,
        )
        results[exp.name] = result

    # Phase 4 — build from winners
    if phase4_requested:
        phase4_configs = build_phase4(results)
        # Only run the ones that were requested
        if args.run:
            phase4_configs = [c for c in phase4_configs if c.name in run_names]
        for exp in phase4_configs:
            exp.epochs = args.epochs
            result = train_experiment(
                exp, args.data_dir, limit=args.limit,
                profile=profile, output_dir=output_dir,
                skip_vgg=args.skip_vgg,
            )
            results[exp.name] = result

    # Summary
    print(f"\n{'='*80}")
    print("  RESULTS SUMMARY")
    print(f"{'='*80}")

    # Sort by composite_v3 if available, else composite_score
    def _sort_key(item):
        m = item[1].metrics
        return m.get("composite_v3", m.get("composite_score", 0))

    sorted_results = sorted(results.items(), key=_sort_key, reverse=True)

    for name, res in sorted_results:
        m = MangaMetrics(**{k: v for k, v in res.metrics.items()
                           if k in MangaMetrics.__dataclass_fields__})
        print(f"  {format_metrics_row(name, m, res.time_seconds)}")

    # Best model
    if sorted_results:
        best_name = sorted_results[0][0]
        best_src = output_dir / f"{best_name}.pt"
        best_dst = output_dir / "best_model.pt"
        if best_src.exists():
            shutil.copy2(best_src, best_dst)
            print(f"\nBest model: {best_name} → {best_dst}")

    # Delta analysis vs baseline
    if "01_baseline" in results:
        baseline_score = results["01_baseline"].metrics.get("composite_score", 0)
        print(f"\nDelta vs baseline (composite_score={baseline_score:.4f}):")
        for name, res in sorted_results:
            if name == "01_baseline":
                continue
            sc = res.metrics.get("composite_score", 0)
            delta = sc - baseline_score
            sign = "+" if delta >= 0 else ""
            print(f"  {name:<22s} {sign}{delta:.4f}")

    # Save results JSON
    results_json = {
        name: {
            "config": res.config,
            "metrics": res.metrics,
            "best_val_loss": res.best_val_loss,
            "time_seconds": res.time_seconds,
        }
        for name, res in results.items()
    }
    json_path = output_dir / "results.json"
    with open(json_path, "w") as f:
        json.dump(results_json, f, indent=2, default=lambda x: float(x))
    print(f"\nResults saved: {json_path}")


def prepare_mini(data_dir: str, n: int, output_dir: str = "data/manga_mini",
                  min_brightness: float = 15, max_brightness: float = 245,
                  seed: int = 42) -> None:
    """Prepare a mini-dataset of N random filtered pairs."""
    import cv2

    src = Path(data_dir)
    dst = Path(output_dir)
    inputs_src = src / "inputs"
    manga_src = src / "manga"

    if not inputs_src.exists() or not manga_src.exists():
        print(f"ERROR: {src} must contain inputs/ and manga/ subdirectories")
        return

    # Collect valid pairs (both input and manga exist)
    pairs = []
    for manga_path in sorted(manga_src.glob("*.png")):
        input_path = inputs_src / manga_path.name
        if input_path.exists():
            pairs.append(manga_path.name)

    print(f"Total pairs found: {len(pairs)}")

    # Filter by brightness
    filtered = []
    skipped = 0
    for name in pairs:
        img = cv2.imread(str(manga_src / name), cv2.IMREAD_GRAYSCALE)
        if img is None:
            skipped += 1
            continue
        mean_brightness = img.mean()
        if min_brightness <= mean_brightness <= max_brightness:
            filtered.append((name, mean_brightness))
        else:
            skipped += 1

    print(f"After brightness filter [{min_brightness}, {max_brightness}]: "
          f"{len(filtered)} valid, {skipped} filtered out")

    if len(filtered) == 0:
        print("ERROR: No pairs passed brightness filter")
        return

    # Random sample
    rng = random.Random(seed)
    n = min(n, len(filtered))
    selected = rng.sample(filtered, n)

    # Copy to output
    dst_inputs = dst / "inputs"
    dst_manga = dst / "manga"
    dst_inputs.mkdir(parents=True, exist_ok=True)
    dst_manga.mkdir(parents=True, exist_ok=True)

    avg_brightness = 0.0
    for name, brightness in selected:
        shutil.copy2(inputs_src / name, dst_inputs / name)
        shutil.copy2(manga_src / name, dst_manga / name)
        avg_brightness += brightness

    avg_brightness /= len(selected)
    print(f"Copied {len(selected)} pairs to {dst}")
    print(f"Average manga brightness: {avg_brightness:.1f}")


def main():
    parser = argparse.ArgumentParser(description="MangaNet ablation experiments")
    parser.add_argument("--data-dir", required=True, help="Path to manga data (inputs/ + manga/)")
    parser.add_argument("--model-type", choices=["manga", "manga-v3"], default="manga",
                        help="Model type: manga (V1) or manga-v3")
    parser.add_argument("--limit", type=int, default=None, help="Use only N pairs from dataset")
    parser.add_argument("--epochs", type=int, default=30, help="Epochs per experiment")
    parser.add_argument("--profile", choices=list(PROFILES.keys()), default=None,
                        help="Device profile (auto-detect if omitted)")
    parser.add_argument("--run", default=None,
                        help="Run specific experiment(s), comma-separated (e.g. 01_baseline,02_dark_boost_3)")
    parser.add_argument("--output-dir", default="experiments", help="Output directory")
    parser.add_argument("--skip-vgg", action="store_true",
                        help="Skip experiments requiring VGG (05_perceptual)")
    parser.add_argument("--prepare-mini", type=int, metavar="N", default=None,
                        help="Prepare a mini-dataset of N filtered pairs, then exit")
    args = parser.parse_args()

    if args.prepare_mini is not None:
        prepare_mini(args.data_dir, args.prepare_mini)
        return

    run_all(args)


if __name__ == "__main__":
    main()
