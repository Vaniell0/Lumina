"""Loss functions for manga neural stylization training.

Extracted from train.py + new losses for ablation study.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def sobel_edges_batch(x: torch.Tensor) -> torch.Tensor:
    """Compute Sobel edge magnitude on a batch of images.

    Input: (B, C, H, W) float tensor [0, 1]
    Output: (B, 1, H, W) edge magnitude
    """
    gray = x.mean(dim=1, keepdim=True)

    sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
                            dtype=x.dtype, device=x.device).view(1, 1, 3, 3)
    sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]],
                            dtype=x.dtype, device=x.device).view(1, 1, 3, 3)

    gx = F.conv2d(gray, sobel_x, padding=1)
    gy = F.conv2d(gray, sobel_y, padding=1)
    return torch.sqrt(gx * gx + gy * gy + 1e-8)


def weighted_l1(pred: torch.Tensor, target: torch.Tensor,
                dark_boost: float = 3.0) -> torch.Tensor:
    """L1 loss weighted by target darkness — ink lines get dark_boost x more weight."""
    gray = target.mean(dim=1, keepdim=True)
    weight = 1.0 + dark_boost * (1.0 - gray)  # white=1.0, black=1+dark_boost
    return (weight * (pred - target).abs()).mean()


def fft_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """L1 loss on FFT magnitude spectra — penalizes missing high-frequency detail."""
    pred_gray = pred.mean(dim=1)
    tgt_gray = target.mean(dim=1)
    fft_pred = torch.fft.rfft2(pred_gray)
    fft_tgt = torch.fft.rfft2(tgt_gray)
    return (fft_pred.abs() - fft_tgt.abs()).abs().mean()


def highfreq_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Penalize blurriness by comparing Laplacian (high-frequency energy)."""
    lap = torch.tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]],
                       dtype=pred.dtype, device=pred.device).view(1, 1, 3, 3)

    pred_gray = pred.mean(dim=1, keepdim=True)
    tgt_gray = target.mean(dim=1, keepdim=True)

    lap_pred = F.conv2d(pred_gray, lap, padding=1)
    lap_tgt = F.conv2d(tgt_gray, lap, padding=1)

    return (lap_pred.abs() - lap_tgt.abs()).abs().mean()


# --- New losses ---

def charbonnier_loss(pred: torch.Tensor, target: torch.Tensor,
                     eps: float = 1e-3) -> torch.Tensor:
    """Charbonnier loss: sqrt((pred - target)^2 + eps^2).

    Smoother than L1 near zero — better gradients for fine details.
    """
    diff = pred - target
    return torch.sqrt(diff * diff + eps * eps).mean()


def weighted_charbonnier(pred: torch.Tensor, target: torch.Tensor,
                         dark_boost: float = 3.0, eps: float = 1e-3) -> torch.Tensor:
    """Charbonnier loss with ink emphasis — dark pixels get dark_boost x weight."""
    gray = target.mean(dim=1, keepdim=True)
    weight = 1.0 + dark_boost * (1.0 - gray)
    diff = pred - target
    return (weight * torch.sqrt(diff * diff + eps * eps)).mean()


def focal_frequency_loss(pred: torch.Tensor, target: torch.Tensor,
                         alpha: float = 1.0) -> torch.Tensor:
    """Focal Frequency Loss (ICCV 2021 inspired).

    Adaptively weights frequency components — hard frequencies (large error)
    get exponentially more weight. Focuses learning on missing screentone/detail.
    """
    pred_gray = pred.mean(dim=1)
    tgt_gray = target.mean(dim=1)

    fft_pred = torch.fft.rfft2(pred_gray)
    fft_tgt = torch.fft.rfft2(tgt_gray)

    # Per-frequency error
    freq_error = (fft_pred.abs() - fft_tgt.abs()).abs()

    # Focal weight: harder frequencies get more weight
    with torch.no_grad():
        weight = freq_error.detach() ** alpha
        weight = weight / (weight.mean() + 1e-8)

    return (weight * freq_error).mean()


def saturation_loss(output: torch.Tensor) -> torch.Tensor:
    """Penalize color in output — manga should be grayscale.

    Measures channel variance per pixel: if R=G=B, variance=0 (gray).
    Much stronger signal than grayscale_style_loss which only matches stats.
    """
    channel_mean = output.mean(dim=1, keepdim=True)  # (B, 1, H, W)
    return ((output - channel_mean) ** 2).mean()


def content_preservation_loss(photo: torch.Tensor, output: torch.Tensor) -> torch.Tensor:
    """Preserve luminance structure from input photo in output.

    Compares grayscale versions at multiple scales — gives direct
    per-pixel feedback about what the output should look like.
    Stronger than structure_loss which only uses coarse scales (4/8/16).
    """
    photo_g = photo.mean(dim=1, keepdim=True)
    out_g = output.mean(dim=1, keepdim=True)

    # Multi-scale: pixel-level + 2x + 4x downsampled
    loss = F.l1_loss(out_g, photo_g)  # full resolution
    for scale in [2, 4]:
        loss = loss + F.l1_loss(
            F.avg_pool2d(out_g, scale),
            F.avg_pool2d(photo_g, scale),
        )
    return loss / 3.0


def binarization_loss(output: torch.Tensor) -> torch.Tensor:
    """Penalize gray pixels — manga should be black or white.

    4*x*(1-x) = 0 at x=0,1 and max=1 at x=0.5.
    """
    gray = output.mean(dim=1)
    return (4.0 * gray * (1.0 - gray)).mean()


def ink_consistency_loss(output: torch.Tensor, dark_thresh: float = 0.3) -> torch.Tensor:
    """Dark areas should be solid black (low variance), not noisy gray."""
    gray = output.mean(dim=1)
    dark_mask = (gray < dark_thresh).float()
    n_dark = dark_mask.sum()
    if n_dark < 1.0:
        return torch.tensor(0.0, device=output.device)
    dark_vals = gray * dark_mask
    dark_mean = dark_vals.sum() / n_dark
    dark_var = ((gray - dark_mean) * dark_mask).pow(2).sum() / n_dark
    return dark_var


def local_hf_energy_loss(output: torch.Tensor, real_manga: torch.Tensor,
                         patch_size: int = 32) -> torch.Tensor:
    """Match local high-frequency energy between output and real manga.

    Compares Laplacian energy in sliding patches — captures WHERE
    screentone/hatching should appear, not just global FFT.
    """
    lap = torch.tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]],
                       dtype=output.dtype, device=output.device).view(1, 1, 3, 3)

    out_gray = output.mean(dim=1, keepdim=True)
    real_gray = real_manga.mean(dim=1, keepdim=True)

    lap_out = F.conv2d(out_gray, lap, padding=1).abs()
    lap_real = F.conv2d(real_gray, lap, padding=1).abs()

    # Unfold into patches and compute mean energy per patch
    p = patch_size
    out_patches = lap_out.unfold(2, p, p).unfold(3, p, p)
    real_patches = lap_real.unfold(2, p, p).unfold(3, p, p)

    out_energy = out_patches.mean(dim=(-1, -2))
    real_energy = real_patches.mean(dim=(-1, -2))

    return F.l1_loss(out_energy, real_energy)


def white_area_loss(tone_map: torch.Tensor, target: torch.Tensor,
                    white_thresh: float = 0.9) -> torch.Tensor:
    """Penalize dirty white areas — where target is white, tone should be clean 1.0.

    Prevents the 'sandy' noise in flat white regions.
    """
    target_gray = target.mean(dim=1, keepdim=True)
    white_mask = (target_gray > white_thresh).float()
    n_white = white_mask.sum()
    if n_white < 1.0:
        return torch.tensor(0.0, device=tone_map.device)
    # Penalize deviation from 1.0 in white areas
    return ((1.0 - tone_map) * white_mask).sum() / n_white


def line_supervision_loss(line_mask: torch.Tensor, target_edges: torch.Tensor,
                          threshold: float = 0.3) -> torch.Tensor:
    """L1 between predicted line mask and binarized Sobel edges of target.

    Gives direct supervision: line_mask should fire where target has edges.
    """
    edge_binary = (target_edges > threshold).float()
    return F.l1_loss(line_mask, edge_binary)


def tone_smoothness_loss(tone_map: torch.Tensor, line_mask: torch.Tensor) -> torch.Tensor:
    """Laplacian penalty on tone in non-line areas — tone should be smooth.

    Applies Laplacian filter to tone_map masked by (1 - line_mask).
    High Laplacian = noisy tone → penalize.
    """
    lap = torch.tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]],
                       dtype=tone_map.dtype, device=tone_map.device).view(1, 1, 3, 3)
    tone_area = tone_map * (1 - line_mask.detach())
    return F.conv2d(tone_area, lap, padding=1).abs().mean()


def bimodal_loss(output: torch.Tensor) -> torch.Tensor:
    """Penalize mid-tone pixels — manga has bimodal brightness (white paper + black ink).

    Pixels in [0.3, 0.7] range get penalized. Encourages the model to commit
    to either white or black rather than producing muddy grays.
    """
    gray = output.mean(dim=1)  # (B, H, W)
    # Smooth penalty: peaks at 0.5, zero at 0.0 and 1.0
    # Using sin^2 which is smooth and differentiable everywhere
    penalty = torch.sin(gray * 3.14159) ** 2
    return penalty.mean()


def line_sharpness_loss(line_mask: torch.Tensor) -> torch.Tensor:
    """Encourage sharp line edges via Laplacian magnitude.

    High Laplacian = sharp edges in line_mask → good.
    We maximize sharpness by minimizing -|Laplacian|.
    """
    lap = torch.tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]],
                       dtype=line_mask.dtype, device=line_mask.device).view(1, 1, 3, 3)
    lap_out = F.conv2d(line_mask, lap, padding=1)
    return -lap_out.abs().mean()


def tone_flatness_loss(tone_map: torch.Tensor, line_mask: torch.Tensor) -> torch.Tensor:
    """Tone areas (non-line) should be locally flat — like fill or screentone, not gradients.

    Computes local variance in non-line regions and penalizes it.
    """
    non_line = (1 - line_mask.detach())
    # Local variance via avg_pool
    local_mean = F.avg_pool2d(tone_map, 5, stride=1, padding=2)
    diff = tone_map - local_mean
    local_var = F.avg_pool2d(diff * diff, 5, stride=1, padding=2)
    # Only penalize in non-line areas
    masked_var = local_var * non_line
    return masked_var.mean()


def feature_distill_loss(student_proj: torch.Tensor,
                         teacher_feat: torch.Tensor) -> torch.Tensor:
    """Cosine-distance distillation loss between student-projected features and
    a pretrained teacher (V-JEPA / DINOv2).

    Both inputs (B, D). Teacher is detached — only the student adapter and backbone
    receive gradients. Cosine is scale-invariant so the student does not need to
    match teacher magnitude.
    """
    s = F.normalize(student_proj, dim=-1)
    t = F.normalize(teacher_feat.detach(), dim=-1)
    return (1.0 - (s * t).sum(dim=-1)).mean()


def _build_vgg16_features(up_to_layer: int = 15) -> nn.Sequential:
    """Build VGG16 feature extractor without torchvision dependency.

    Layers (up to relu3_3 = index 15):
      0: Conv2d(3,64)   1: ReLU  2: Conv2d(64,64)   3: ReLU       ← relu1_2
      4: MaxPool2d
      5: Conv2d(64,128) 6: ReLU  7: Conv2d(128,128)  8: ReLU       ← relu2_2
      9: MaxPool2d
     10: Conv2d(128,256) 11: ReLU 12: Conv2d(256,256) 13: ReLU
     14: Conv2d(256,256) 15: ReLU                                   ← relu3_3
    """
    cfg = [
        (3, 64), "R", (64, 64), "R",     # block 1
        "M",
        (64, 128), "R", (128, 128), "R",  # block 2
        "M",
        (128, 256), "R", (256, 256), "R", (256, 256), "R",  # block 3
    ]
    layers: list[nn.Module] = []
    for item in cfg:
        if len(layers) > up_to_layer:
            break
        if item == "R":
            layers.append(nn.ReLU(inplace=True))
        elif item == "M":
            layers.append(nn.MaxPool2d(2, 2))
        else:
            in_c, out_c = item
            layers.append(nn.Conv2d(in_c, out_c, 3, padding=1))
    return nn.Sequential(*layers[:up_to_layer + 1])


class VGGPerceptualLoss(nn.Module):
    """VGG-based perceptual loss, CPU-friendly with precomputed target features.

    Uses a manually-defined VGG16 feature extractor (no torchvision dependency).
    Weights are loaded from PyTorch hub cache or downloaded on first use.

    Usage:
        vgg_loss = VGGPerceptualLoss()
        vgg_loss.precompute_targets(target_batch)   # once at start
        loss = vgg_loss(pred_batch)                  # during training
    """

    # VGG layers to extract features from (relu1_2, relu2_2, relu3_3)
    _LAYERS = [3, 8, 15]

    def __init__(self, device: torch.device | None = None):
        super().__init__()
        self._vgg = None
        self._device = device
        self._target_cache: dict[int, list[torch.Tensor]] = {}
        self._mean = None
        self._std = None
        self._disabled = False

    def _ensure_vgg(self, device: torch.device) -> None:
        if self._vgg is not None:
            return

        self._vgg = _build_vgg16_features(max(self._LAYERS))

        # Load pretrained VGG16 weights from PyTorch hub cache or download
        weights_url = "https://download.pytorch.org/models/vgg16-397923af.pth"
        try:
            state = torch.hub.load_state_dict_from_url(
                weights_url, map_location=device, weights_only=True
            )
        except Exception as e:
            print(f"  WARNING: Cannot load VGG weights ({e})")
            print("  VGG perceptual loss will be disabled (returns 0).")
            self._disabled = True
            self._device = device
            return

        # Map full VGG16 state_dict keys to our sequential model
        our_state = self._vgg.state_dict()
        for key in our_state:
            if key in state:
                our_state[key] = state[key]
            else:
                # Map "N.weight" → "features.N.weight"
                full_key = f"features.{key}"
                if full_key in state:
                    our_state[key] = state[full_key]
        self._vgg.load_state_dict(our_state)

        self._vgg.to(device).eval()
        for p in self._vgg.parameters():
            p.requires_grad = False
        self._disabled = False
        # ImageNet normalization
        self._mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self._std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
        self._device = device

    def _extract_features(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Extract features at specified VGG layers."""
        x = (x - self._mean) / self._std
        feats = []
        for i, layer in enumerate(self._vgg):
            x = layer(x)
            if i in self._LAYERS:
                feats.append(x)
        return feats

    @torch.no_grad()
    def precompute_targets(self, targets: torch.Tensor) -> None:
        """Precompute and cache VGG features for target images.

        Args:
            targets: (N, C, H, W) tensor of all target images
        """
        device = targets.device if self._device is None else self._device
        self._ensure_vgg(device)
        if self._disabled:
            return
        self._target_cache.clear()

        # Process one at a time to save memory
        for i in range(targets.size(0)):
            img = targets[i:i+1].to(device)
            feats = self._extract_features(img)
            self._target_cache[i] = [f.cpu() for f in feats]

    def forward(self, pred: torch.Tensor,
                target: torch.Tensor | None = None,
                indices: list[int] | None = None) -> torch.Tensor:
        """Compute perceptual loss.

        Two modes:
        1. Direct: pass both pred and target tensors (computes VGG features on both).
        2. Cached: pass only pred + indices (uses precomputed target cache).

        Args:
            pred: (B, C, H, W) predictions
            target: (B, C, H, W) targets (optional, for direct mode)
            indices: which target cache indices this batch corresponds to.
        """
        if self._disabled:
            return torch.tensor(0.0, device=pred.device)

        device = pred.device
        self._ensure_vgg(device)

        pred_feats = self._extract_features(pred)

        if target is not None:
            # Direct mode — compute target features on the fly
            with torch.no_grad():
                tgt_feats_list = self._extract_features(target)
            loss = torch.tensor(0.0, device=device)
            for layer_idx in range(len(self._LAYERS)):
                loss = loss + F.l1_loss(pred_feats[layer_idx], tgt_feats_list[layer_idx])
            return loss / len(self._LAYERS)

        # Cached mode
        if indices is None:
            indices = list(range(pred.size(0)))

        loss = torch.tensor(0.0, device=device)
        for layer_idx in range(len(self._LAYERS)):
            tgt_feats = torch.cat(
                [self._target_cache[i][layer_idx].to(device) for i in indices],
                dim=0
            )
            loss = loss + F.l1_loss(pred_feats[layer_idx], tgt_feats)

        return loss / len(self._LAYERS)
