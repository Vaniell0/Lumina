"""Manga quality metrics for experiment evaluation.

Thorough per-image and batch evaluation: pixel-level, edge/ink quality,
sharpness, structural, and composite scoring for automatic ranking.
"""

from dataclasses import dataclass, field, asdict
from typing import Optional

import torch
import torch.nn.functional as F
import numpy as np


@dataclass
class DecomposedMetrics:
    """Metrics specific to DecomposedHead (V2/V3 with line_mask + tone_map)."""
    line_binarization: float = 0.0   # % of line_mask pixels >0.8 or <0.2. Goal: >70%
    line_precision: float = 0.0      # line_mask vs Sobel(target) — lines where needed
    line_recall: float = 0.0         # all target edges found
    line_f1: float = 0.0             # harmonic mean
    tone_purity: float = 0.0         # mean tone_map in white target areas. Goal: >0.95
    tone_smoothness: float = 0.0     # Laplacian var of tone_map in non-line zones. Goal: <0.005
    soft_threshold_temp: float = 0.0 # current SoftThreshold temperature (training progress)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class MangaMetrics:
    # Pixel-level
    ssim: float = 0.0               # structural similarity [0,1] ↑
    psnr: float = 0.0               # peak SNR [dB] ↑
    mae: float = 0.0                # mean absolute error ↓

    # Edge / ink quality
    edge_precision: float = 0.0     # predicted edge pixels that are correct ↑
    edge_recall: float = 0.0        # target edge pixels that are found ↑
    edge_f1: float = 0.0            # harmonic mean of precision/recall ↑
    edge_mae: float = 0.0           # Sobel magnitude L1 ↓

    # Ink / darkness
    ink_coverage: float = 0.0       # % pixels < 0.3 brightness (pred)
    ink_coverage_target: float = 0.0
    ink_coverage_error: float = 0.0 # |pred - target| coverage difference ↓
    ink_density_histogram: list = field(default_factory=list)  # 10-bin dark areas

    # Sharpness / detail
    laplacian_var: float = 0.0      # variance of Laplacian (blur detector) ↑
    hf_energy: float = 0.0          # high-frequency energy (FFT) ↑
    hf_energy_ratio: float = 0.0    # pred_hf / target_hf → closer to 1.0

    # Structural
    contrast_ratio: float = 0.0     # max/min luminance ↑
    tone_distribution: list = field(default_factory=list)  # 6-bin histogram

    # Composite
    composite_score: float = 0.0    # weighted combination for ranking

    def to_dict(self) -> dict:
        return asdict(self)


def _ssim_single(pred: np.ndarray, target: np.ndarray,
                 C1: float = 0.01**2, C2: float = 0.03**2) -> float:
    """SSIM between two grayscale images (H, W) in [0, 1]."""
    mu_p = pred.mean()
    mu_t = target.mean()
    sigma_p = pred.var()
    sigma_t = target.var()
    sigma_pt = ((pred - mu_p) * (target - mu_t)).mean()

    num = (2 * mu_p * mu_t + C1) * (2 * sigma_pt + C2)
    den = (mu_p**2 + mu_t**2 + C1) * (sigma_p + sigma_t + C2)
    return float(num / den)


def _psnr(pred: np.ndarray, target: np.ndarray) -> float:
    """PSNR in dB. Images in [0, 1]."""
    mse = ((pred - target) ** 2).mean()
    if mse < 1e-10:
        return 50.0
    return float(10 * np.log10(1.0 / mse))


def _sobel_edges_np(gray: np.ndarray) -> np.ndarray:
    """Sobel edge magnitude from grayscale [0,1] image."""
    import cv2
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    return np.sqrt(gx * gx + gy * gy)


def _edge_precision_recall(pred_edges: np.ndarray, target_edges: np.ndarray,
                           threshold: float = 0.1) -> tuple[float, float, float]:
    """Edge precision, recall, F1 from edge magnitude maps."""
    pred_binary = pred_edges > threshold
    tgt_binary = target_edges > threshold

    tp = (pred_binary & tgt_binary).sum()
    fp = (pred_binary & ~tgt_binary).sum()
    fn = (~pred_binary & tgt_binary).sum()

    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    f1 = 2 * precision * recall / (precision + recall + 1e-8)
    return float(precision), float(recall), float(f1)


def _ink_histogram(gray: np.ndarray, n_bins: int = 10) -> list[float]:
    """Histogram of dark pixel intensities (pixels < 0.3)."""
    dark = gray[gray < 0.3]
    if len(dark) == 0:
        return [0.0] * n_bins
    hist, _ = np.histogram(dark, bins=n_bins, range=(0.0, 0.3))
    total = hist.sum()
    if total > 0:
        hist = hist / total
    return hist.tolist()


def _tone_distribution(gray: np.ndarray) -> list[float]:
    """6-bin tone histogram: white/light/mid/dark/black/ink."""
    bins = [0.0, 0.05, 0.2, 0.4, 0.7, 0.9, 1.01]
    hist, _ = np.histogram(gray, bins=bins)
    total = hist.sum()
    if total > 0:
        hist = hist / total
    return hist.tolist()


def _laplacian_variance(gray: np.ndarray) -> float:
    """Variance of Laplacian — higher = sharper."""
    import cv2
    lap = cv2.Laplacian(gray, cv2.CV_32F)
    return float(lap.var())


def _hf_energy(gray: np.ndarray) -> float:
    """High-frequency energy via FFT (top 75% of frequencies)."""
    fft = np.fft.rfft2(gray)
    mag = np.abs(fft)
    h, w = mag.shape
    # Mask out low frequencies (center 25%)
    ch, cw = h // 4, w // 4
    mask = np.ones_like(mag)
    mask[:ch, :cw] = 0
    return float((mag * mask).mean())


def compute_metrics(pred: torch.Tensor, target: torch.Tensor) -> MangaMetrics:
    """Compute full MangaMetrics for a batch of predictions vs targets.

    Args:
        pred: (B, C, H, W) in [0, 1]
        target: (B, C, H, W) in [0, 1]

    Returns:
        MangaMetrics averaged over the batch.
    """
    import cv2

    pred_np = pred.detach().cpu().numpy()
    target_np = target.detach().cpu().numpy()
    B = pred_np.shape[0]

    # Accumulators
    ssim_sum = 0.0
    psnr_sum = 0.0
    mae_sum = 0.0
    ep_sum, er_sum, ef1_sum = 0.0, 0.0, 0.0
    edge_mae_sum = 0.0
    ink_cov_sum, ink_cov_tgt_sum = 0.0, 0.0
    lap_var_sum = 0.0
    hf_sum, hf_tgt_sum = 0.0, 0.0
    contrast_sum = 0.0
    ink_hist_acc = None
    tone_acc = None

    for i in range(B):
        p = pred_np[i].transpose(1, 2, 0)    # (H, W, C)
        t = target_np[i].transpose(1, 2, 0)

        p_gray = p.mean(axis=2).astype(np.float32)
        t_gray = t.mean(axis=2).astype(np.float32)

        # Pixel-level
        ssim_sum += _ssim_single(p_gray, t_gray)
        psnr_sum += _psnr(p, t)
        mae_sum += np.abs(p - t).mean()

        # Edge metrics
        p_edges = _sobel_edges_np(p_gray)
        t_edges = _sobel_edges_np(t_gray)
        # Normalize edge maps
        p_emax = p_edges.max()
        t_emax = t_edges.max()
        if p_emax > 1e-6:
            p_edges_n = p_edges / p_emax
        else:
            p_edges_n = p_edges
        if t_emax > 1e-6:
            t_edges_n = t_edges / t_emax
        else:
            t_edges_n = t_edges

        ep, er, ef1 = _edge_precision_recall(p_edges_n, t_edges_n)
        ep_sum += ep
        er_sum += er
        ef1_sum += ef1
        edge_mae_sum += np.abs(p_edges_n - t_edges_n).mean()

        # Ink coverage
        p_ink = (p_gray < 0.3).mean()
        t_ink = (t_gray < 0.3).mean()
        ink_cov_sum += p_ink
        ink_cov_tgt_sum += t_ink

        # Ink histogram
        ih = _ink_histogram(p_gray)
        if ink_hist_acc is None:
            ink_hist_acc = np.array(ih)
        else:
            ink_hist_acc += np.array(ih)

        # Sharpness
        lap_var_sum += _laplacian_variance(p_gray)

        # HF energy
        p_hf = _hf_energy(p_gray)
        t_hf = _hf_energy(t_gray)
        hf_sum += p_hf
        hf_tgt_sum += t_hf

        # Contrast
        p_min = p_gray.min()
        p_max = p_gray.max()
        contrast_sum += (p_max / (p_min + 1e-6))

        # Tone distribution
        td = _tone_distribution(p_gray)
        if tone_acc is None:
            tone_acc = np.array(td)
        else:
            tone_acc += np.array(td)

    # Average
    m = MangaMetrics()
    m.ssim = ssim_sum / B
    m.psnr = psnr_sum / B
    m.mae = mae_sum / B
    m.edge_precision = ep_sum / B
    m.edge_recall = er_sum / B
    m.edge_f1 = ef1_sum / B
    m.edge_mae = edge_mae_sum / B
    m.ink_coverage = ink_cov_sum / B
    m.ink_coverage_target = ink_cov_tgt_sum / B
    m.ink_coverage_error = abs(m.ink_coverage - m.ink_coverage_target)
    m.ink_density_histogram = (ink_hist_acc / B).tolist()
    m.laplacian_var = lap_var_sum / B
    m.hf_energy = hf_sum / B
    m.hf_energy_ratio = (hf_sum / B) / (hf_tgt_sum / B + 1e-8)
    m.contrast_ratio = contrast_sum / B
    m.tone_distribution = (tone_acc / B).tolist()

    # Composite score
    m.composite_score = _composite_score(m)

    return m


def _norm_clamp(val: float, lo: float = 0.0, hi: float = 1.0) -> float:
    """Normalize value to [0, 1] within expected range."""
    return max(0.0, min(1.0, (val - lo) / (hi - lo + 1e-8)))


def _composite_score(m: MangaMetrics) -> float:
    """Weighted composite score for automatic ranking.

    Edge F1 + SSIM = 55% weight — best correlation with manga visual quality.
    """
    score = (
        0.30 * m.edge_f1
        + 0.25 * m.ssim
        + 0.15 * _norm_clamp(m.laplacian_var, 0.0, 0.05)
        + 0.15 * max(0.0, 1.0 - m.ink_coverage_error * 10)
        + 0.10 * max(0.0, 1.0 - abs(m.hf_energy_ratio - 1.0))
        + 0.05 * _norm_clamp(m.contrast_ratio, 1.0, 50.0)
    )
    return float(score)


def compute_decomposed_metrics(
    line_mask: torch.Tensor,
    tone_map: torch.Tensor,
    target: torch.Tensor,
    model: Optional[object] = None,
) -> DecomposedMetrics:
    """Compute DecomposedHead-specific metrics.

    Args:
        line_mask: (B, 1, H, W) in [0, 1] — predicted line mask
        tone_map:  (B, 1, H, W) in [0, 1] — predicted tone map
        target:    (B, C, H, W) in [0, 1] — ground truth image
        model:     optional model to extract SoftThreshold temperature
    """
    import cv2

    dm = DecomposedMetrics()
    line_np = line_mask.detach().cpu().numpy()  # (B, 1, H, W)
    tone_np = tone_map.detach().cpu().numpy()
    tgt_np = target.detach().cpu().numpy()
    B = line_np.shape[0]

    bin_sum = 0.0
    lp_sum, lr_sum, lf1_sum = 0.0, 0.0, 0.0
    purity_sum = 0.0
    smooth_sum = 0.0

    for i in range(B):
        lm = line_np[i, 0]  # (H, W)
        tm = tone_np[i, 0]
        tgt_gray = tgt_np[i].transpose(1, 2, 0).mean(axis=2).astype(np.float32)

        # line_binarization: % of pixels that are decisive (>0.8 or <0.2)
        binary_frac = ((lm > 0.8) | (lm < 0.2)).mean()
        bin_sum += binary_frac

        # line_precision/recall vs Sobel(target)
        t_edges = _sobel_edges_np(tgt_gray)
        t_emax = t_edges.max()
        if t_emax > 1e-6:
            t_edges = t_edges / t_emax
        t_binary = t_edges > 0.15
        l_binary = lm > 0.5

        tp = (l_binary & t_binary).sum()
        fp = (l_binary & ~t_binary).sum()
        fn = (~l_binary & t_binary).sum()
        precision = tp / (tp + fp + 1e-8)
        recall = tp / (tp + fn + 1e-8)
        f1 = 2 * precision * recall / (precision + recall + 1e-8)
        lp_sum += precision
        lr_sum += recall
        lf1_sum += f1

        # tone_purity: mean tone_map where target is white (>0.9)
        white_mask = tgt_gray > 0.9
        if white_mask.sum() > 0:
            purity_sum += tm[white_mask].mean()
        else:
            purity_sum += 1.0  # no white = perfect purity

        # tone_smoothness: Laplacian variance of tone in non-line areas
        non_line = (lm < 0.3).astype(np.float32)
        tone_area = tm * non_line
        if non_line.sum() > 0:
            lap = cv2.Laplacian(tone_area, cv2.CV_32F)
            smooth_sum += float(lap.var())

    dm.line_binarization = float(bin_sum / B)
    dm.line_precision = float(lp_sum / B)
    dm.line_recall = float(lr_sum / B)
    dm.line_f1 = float(lf1_sum / B)
    dm.tone_purity = float(purity_sum / B)
    dm.tone_smoothness = float(smooth_sum / B)

    # Extract SoftThreshold temperature if model provided
    if model is not None:
        for name, param in (model.named_parameters() if hasattr(model, 'named_parameters') else []):
            if 'log_temp' in name:
                dm.soft_threshold_temp = float(param.exp().item())
                break

    return dm


def composite_score_v3(base: MangaMetrics, decomposed: DecomposedMetrics) -> float:
    """Extended composite score that includes DecomposedHead metrics.

    Weights: 25% edge_f1, 20% ssim, 15% line_f1, 10% line_binarization,
             10% tone_purity, 10% sharpness, 5% ink_match, 5% tone_smoothness
    """
    # tone_smoothness: lower is better, map <0.01 → 1.0, >0.03 → 0.0
    smooth_score = max(0.0, 1.0 - decomposed.tone_smoothness / 0.03)

    score = (
        0.25 * base.edge_f1
        + 0.20 * base.ssim
        + 0.15 * decomposed.line_f1
        + 0.10 * decomposed.line_binarization
        + 0.10 * min(1.0, decomposed.tone_purity)
        + 0.10 * _norm_clamp(base.laplacian_var, 0.0, 0.05)
        + 0.05 * max(0.0, 1.0 - base.ink_coverage_error * 10)
        + 0.05 * smooth_score
    )
    return float(score)


def format_metrics_row(name: str, m: MangaMetrics, time_s: float = 0.0) -> str:
    """Format a single experiment result as a table row."""
    return (
        f"{name:<22s} "
        f"comp={m.composite_score:.4f}  "
        f"ssim={m.ssim:.4f}  "
        f"psnr={m.psnr:.1f}  "
        f"edge_f1={m.edge_f1:.4f}  "
        f"ink_err={m.ink_coverage_error:.4f}  "
        f"lap={m.laplacian_var:.5f}  "
        f"hf_ratio={m.hf_energy_ratio:.3f}  "
        f"time={time_s:.1f}s"
    )


def format_decomposed_row(name: str, dm: DecomposedMetrics) -> str:
    """Format DecomposedMetrics as a table row."""
    return (
        f"{name:<22s} "
        f"line_bin={dm.line_binarization:.3f}  "
        f"line_f1={dm.line_f1:.4f}  "
        f"tone_pur={dm.tone_purity:.4f}  "
        f"tone_sm={dm.tone_smoothness:.5f}  "
        f"temp={dm.soft_threshold_temp:.2f}"
    )
