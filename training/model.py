"""DS-UNet-SE model — mirrors the C++ architecture in neural/model.hpp."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DSConvBlock(nn.Module):
    """
    Two depthwise-separable convolutions + residual connection.

    DSConv(C_in→C_out) → DSConv(C_out→C_out, no final ReLU on BN)
    + Residual: Conv1x1(C_in→C_out)+BN if C_in≠C_out, else identity
    → ReLU
    """

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        # First DS conv
        self.dw1 = nn.Conv2d(in_ch, in_ch, 3, padding=1, groups=in_ch, bias=True)
        self.bn1 = nn.BatchNorm2d(in_ch)
        self.pw1 = nn.Conv2d(in_ch, out_ch, 1, bias=True)
        self.bn2 = nn.BatchNorm2d(out_ch)

        # Second DS conv
        self.dw2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, groups=out_ch, bias=True)
        self.bn3 = nn.BatchNorm2d(out_ch)
        self.pw2 = nn.Conv2d(out_ch, out_ch, 1, bias=True)
        self.bn4 = nn.BatchNorm2d(out_ch)

        # Residual projection
        self.has_proj = in_ch != out_ch
        if self.has_proj:
            self.res_proj = nn.Conv2d(in_ch, out_ch, 1, bias=True)
            self.res_bn = nn.BatchNorm2d(out_ch)

        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu(self.bn1(self.dw1(x)))
        out = self.relu(self.bn2(self.pw1(out)))
        out = self.relu(self.bn3(self.dw2(out)))
        out = self.bn4(self.pw2(out))  # No ReLU before residual add

        if self.has_proj:
            res = self.res_bn(self.res_proj(x))
        else:
            res = x

        return self.relu(out + res)


class SEBlock(nn.Module):
    """Squeeze-and-Excitation block."""

    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        mid = channels // reduction
        self.fc1 = nn.Linear(channels, mid)
        self.fc2 = nn.Linear(mid, channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.shape
        s = x.mean(dim=(2, 3))  # (B, C)
        s = self.relu(self.fc1(s))
        s = torch.sigmoid(self.fc2(s))
        return x * s.view(b, c, 1, 1)


class BottleneckBlock(nn.Module):
    """DSConvBlock + SE."""

    def __init__(self, in_ch: int, out_ch: int, se_reduction: int = 4):
        super().__init__()
        self.block = DSConvBlock(in_ch, out_ch)
        self.se = SEBlock(out_ch, se_reduction)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.se(self.block(x))


class DSUNetSE(nn.Module):
    """
    DS-UNet-SE (~73K parameters).

    Input:  (B, 3, 128, 128)
    Output: (B, out_channels, 128, 128)

    Architecture:
      enc1: DSConvBlock(3→16), pool → 64×64
      enc2: DSConvBlock(16→32), pool → 32×32
      enc3: DSConvBlock(32→64), pool → 16×16
      bottleneck: DSConvBlock(64→96) + SE(96, r=4)
      dec3: reduce(160→64) + DSConvBlock(64→64)
      dec2: reduce(96→32) + DSConvBlock(32→32)
      dec1: reduce(48→16) + DSConvBlock(16→16)
      head: Conv1x1(16→out_ch) + Sigmoid
    """

    def __init__(self, out_channels: int = 3):
        super().__init__()
        self.out_channels = out_channels

        # Encoder
        self.enc1 = DSConvBlock(3, 16)
        self.enc2 = DSConvBlock(16, 32)
        self.enc3 = DSConvBlock(32, 64)
        self.pool = nn.MaxPool2d(2, 2)

        # Bottleneck
        self.bottleneck = BottleneckBlock(64, 96, se_reduction=4)

        # Decoder
        self.dec3_reduce = nn.Conv2d(96 + 64, 64, 1, bias=True)
        self.dec3_reduce_bn = nn.BatchNorm2d(64)
        self.dec3 = DSConvBlock(64, 64)

        self.dec2_reduce = nn.Conv2d(64 + 32, 32, 1, bias=True)
        self.dec2_reduce_bn = nn.BatchNorm2d(32)
        self.dec2 = DSConvBlock(32, 32)

        self.dec1_reduce = nn.Conv2d(32 + 16, 16, 1, bias=True)
        self.dec1_reduce_bn = nn.BatchNorm2d(16)
        self.dec1 = DSConvBlock(16, 16)

        self.up = nn.Upsample(scale_factor=2, mode="nearest")
        self.relu = nn.ReLU(inplace=True)

        # Output head
        self.head = nn.Sequential(
            nn.Conv2d(16, out_channels, 1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Encoder
        e1 = self.enc1(x)                    # 128×128×16
        e2 = self.enc2(self.pool(e1))        # 64×64×32
        e3 = self.enc3(self.pool(e2))        # 32×32×64

        # Bottleneck
        b = self.bottleneck(self.pool(e3))   # 16×16×96

        # Decoder with skip connections
        u3 = torch.cat([self.up(b), e3], dim=1)           # 32×32×160
        d3 = self.relu(self.dec3_reduce_bn(self.dec3_reduce(u3)))
        d3 = self.dec3(d3)                                 # 32×32×64

        u2 = torch.cat([self.up(d3), e2], dim=1)          # 64×64×96
        d2 = self.relu(self.dec2_reduce_bn(self.dec2_reduce(u2)))
        d2 = self.dec2(d2)                                 # 64×64×32

        u1 = torch.cat([self.up(d2), e1], dim=1)          # 128×128×48
        d1 = self.relu(self.dec1_reduce_bn(self.dec1_reduce(u1)))
        d1 = self.dec1(d1)                                 # 128×128×16

        return self.head(d1)


# Charset matching ascii.cpp extended ramp + directional glyphs (32 chars)
# [0]     space        — empty (brightness < 15)
# [1-3]   . ' `        — EXTENDED_SPARSE
# [4-11]  * + = ~ ^ : ; , — EXTENDED_LIGHT
# [12-19] $ X 0 O 8 Q D Z — EXTENDED_MEDIUM
# [20-27] @ # % & W M B N — EXTENDED_DENSE
# [28-31] ─ │ / \      — DIRECTIONAL (strong edges)
CHARSET = " .'`*+=~^:;,$X0O8QDZ@#%&WMBN\u2500\u2502/\\"
N_GLYPHS = len(CHARSET)  # 32


class CharGridNet(nn.Module):
    """
    Direct character grid predictor (~24K parameters).

    Input:  (B, 3, W, H)  — fully convolutional, any size divisible by 4
    Output: glyph_logits (B, N_GLYPHS, H/4, W/4),
            colors       (B, 3, H/4, W/4),
            orientation  (B, 1, H/4, W/4)  — angle in [-pi, pi]

    Architecture:
      enc1: DSConvBlock(3→32),   pool → W/2 x H/2
      enc2: DSConvBlock(32→64),  pool → W/4 x H/4
      enc3: DSConvBlock(64→64),  W/4 x H/4 (identity residual)
      glyph_head:  Conv1x1(64→N_GLYPHS)
      color_head:  Conv1x1(64→3) + Sigmoid
      orient_head: Conv1x1(64→1) + Tanh  — scaled to [-pi, pi]
    """

    def __init__(self, n_glyphs: int = N_GLYPHS):
        super().__init__()
        self.n_glyphs = n_glyphs

        self.enc1 = DSConvBlock(3, 32)
        self.enc2 = DSConvBlock(32, 64)
        self.enc3 = DSConvBlock(64, 64)
        self.pool = nn.MaxPool2d(2, 2)

        self.glyph_head = nn.Conv2d(64, n_glyphs, 1, bias=True)
        self.color_head = nn.Sequential(
            nn.Conv2d(64, 3, 1, bias=True),
            nn.Sigmoid(),
        )
        self.orient_head = nn.Sequential(
            nn.Conv2d(64, 1, 1, bias=True),
            nn.Tanh(),  # output in [-1, 1], scaled to [-pi, pi] externally
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.pool(self.enc1(x))   # W/2 x H/2
        x = self.pool(self.enc2(x))   # W/4 x H/4
        x = self.enc3(x)              # W/4 x H/4
        return self.glyph_head(x), self.color_head(x), self.orient_head(x)


class PixelArtNet(nn.Module):
    """
    Adaptive pixel art generator — multi-scale color prediction.

    Input:  (B, 3, W, H) — any size divisible by 16
    Output: colors at 3 scales + detail map for adaptive rendering

    Architecture:
      enc1: DSConvBlock(3->32),  pool -> /2
      enc2: DSConvBlock(32->64), pool -> /4  -> color_fine  (3, H/4, W/4)  = 4x4 px
      enc3: DSConvBlock(64->64), pool -> /8  -> color_mid   (3, H/8, W/8)  = 8x8 px
      enc4: DSConvBlock(64->64), pool -> /16 -> color_coarse (3, H/16, W/16) = 16x16 px

      detail_head at /4 scale: (1, H/4, W/4) — detail score [0,1]
        high (>0.66) -> use fine  (4x4)
        mid  (0.33-0.66) -> use mid (8x8)
        low  (<0.33) -> use coarse (16x16)

    Target: detail = local color variance (normalized stddev of 4x4 block)
    """

    def __init__(self):
        super().__init__()
        self.enc1 = DSConvBlock(3, 32)
        self.enc2 = DSConvBlock(32, 64)
        self.enc3 = DSConvBlock(64, 64)
        self.enc4 = DSConvBlock(64, 64)
        self.pool = nn.MaxPool2d(2, 2)

        # Color heads at 3 scales
        self.color_fine = nn.Sequential(nn.Conv2d(64, 3, 1, bias=True), nn.Sigmoid())
        self.color_mid = nn.Sequential(nn.Conv2d(64, 3, 1, bias=True), nn.Sigmoid())
        self.color_coarse = nn.Sequential(nn.Conv2d(64, 3, 1, bias=True), nn.Sigmoid())

        # Detail head at fine scale: predicts how much detail to preserve
        self.detail_head = nn.Sequential(nn.Conv2d(64, 1, 1, bias=True), nn.Sigmoid())

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        x = self.pool(self.enc1(x))    # /2
        f2 = self.pool(self.enc2(x))   # /4  (fine features)
        f3 = self.pool(self.enc3(f2))  # /8  (mid features)
        f4 = self.pool(self.enc4(f3))  # /16 (coarse features)

        return {
            "color_fine": self.color_fine(f2),       # (B, 3, H/4, W/4)
            "color_mid": self.color_mid(f3),         # (B, 3, H/8, W/8)
            "color_coarse": self.color_coarse(f4),   # (B, 3, H/16, W/16)
            "detail": self.detail_head(f2),          # (B, 1, H/4, W/4)
        }


class SoftThreshold(nn.Module):
    """Learnable sigmoid with growing temperature.

    Replaces plain Sigmoid in MangaNet head.
    T starts at 1.0, grows via gradient → output becomes binary over training.
    """

    def __init__(self, channels: int = 3):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.log_temp = nn.Parameter(torch.tensor(0.0))  # T=1 initially

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        T = self.log_temp.exp().clamp(max=20.0)
        return torch.sigmoid(T * (x - self.bias))


class SFTBlock(nn.Module):
    """Spatial Feature Transform: encoder modulates decoder via affine transform."""

    def __init__(self, ch: int):
        super().__init__()
        self.gamma_conv = nn.Conv2d(ch, ch, 1, bias=True)
        self.beta_conv = nn.Conv2d(ch, ch, 1, bias=True)

    def forward(self, dec_feat: torch.Tensor, enc_feat: torch.Tensor) -> torch.Tensor:
        return dec_feat * torch.sigmoid(self.gamma_conv(enc_feat)) + self.beta_conv(enc_feat)


class TextureInject(nn.Module):
    """Learnable texture bank for bottleneck — provides screentone/hatching patterns."""

    def __init__(self, n_tex: int = 8, spatial: int = 32, out_ch: int = 128):
        super().__init__()
        self.embed = nn.Parameter(torch.randn(1, n_tex, spatial, spatial) * 0.01)
        self.proj = nn.Conv2d(n_tex, out_ch, 1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tex = self.proj(self.embed.expand(x.size(0), -1, -1, -1))
        # Handle spatial size mismatch (input may differ from 32x32)
        if tex.shape[2:] != x.shape[2:]:
            tex = F.interpolate(tex, size=x.shape[2:], mode="bilinear", align_corners=False)
        return x + tex


class DecomposedHead(nn.Module):
    """Line mask + tone map -> composited grayscale output."""

    def __init__(self, in_ch: int = 24):
        super().__init__()
        self.line_conv = nn.Conv2d(in_ch, 1, 1, bias=True)
        self.tone_conv = nn.Conv2d(in_ch, 1, 1, bias=True)
        self.line_act = SoftThreshold(channels=1)

    def forward(self, feat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        line = self.line_act(self.line_conv(feat))   # (B, 1, H, W) — binary line mask
        tone = torch.sigmoid(self.tone_conv(feat))   # (B, 1, H, W) — tone brightness
        gray = (1 - line) * tone
        return gray.expand(-1, 3, -1, -1), line, tone


class DilatedDSConv(nn.Module):
    """Single depthwise-separable conv with dilation for expanded receptive field.

    Adds ~dilation*4 pixels to effective RF with minimal params (residual).
    """

    def __init__(self, channels: int, dilation: int = 2):
        super().__init__()
        self.dw = nn.Conv2d(channels, channels, 3,
                            padding=dilation, dilation=dilation,
                            groups=channels, bias=True)
        self.bn1 = nn.BatchNorm2d(channels)
        self.pw = nn.Conv2d(channels, channels, 1, bias=True)
        self.bn2 = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu(self.bn1(self.dw(x)))
        out = self.relu(self.bn2(self.pw(out)))
        return out + x  # residual


class MangaNetV3(nn.Module):
    """
    V3: Wider + dilated RF + Sobel input + SE in encoder.

    Changes from V2:
    1. Input: 4ch (RGB + Sobel edge magnitude) — free edge hints
    2. Wider encoder: 32/64/96 (was 24/48/96)
    3. Dilated conv after enc3 — receptive field 12→~28px
    4. SE blocks after enc2 and enc3 — channel attention in encoder
    5. Bottleneck: 96→128 + SE + TextureInject (same as V2)
    6. Decoder: SFT + DSConv at 96/64/32
    7. Head: DecomposedHead(32)

    ~200K params (budget 200K)
    """

    def __init__(self):
        super().__init__()
        # Encoder: 4ch input (RGB + Sobel)
        self.enc1 = DSConvBlock(4, 32)
        self.enc2 = DSConvBlock(32, 64)
        self.enc2_se = SEBlock(64, reduction=4)
        self.enc3 = DSConvBlock(64, 96)
        self.enc3_se = SEBlock(96, reduction=4)
        self.pool = nn.MaxPool2d(2, 2)

        # Dilated conv for expanded receptive field
        self.dilated = DilatedDSConv(96, dilation=2)   # +8px RF → ~28px total

        # Bottleneck + SE + Texture
        self.bottleneck = BottleneckBlock(96, 128, se_reduction=4)
        self.texture = TextureInject(n_tex=8, spatial=32, out_ch=128)

        # Decoder with SFT modulation
        # Stage 3: 128→96
        self.dec3_proj = nn.Conv2d(128, 96, 1, bias=True)
        self.dec3_proj_bn = nn.BatchNorm2d(96)
        self.sft3 = SFTBlock(96)
        self.dec3 = DSConvBlock(96, 96)

        # Stage 2: 96→64
        self.dec2_proj = nn.Conv2d(96, 64, 1, bias=True)
        self.dec2_proj_bn = nn.BatchNorm2d(64)
        self.sft2 = SFTBlock(64)
        self.dec2 = DSConvBlock(64, 64)

        # Stage 1: 64→32
        self.dec1_proj = nn.Conv2d(64, 32, 1, bias=True)
        self.dec1_proj_bn = nn.BatchNorm2d(32)
        self.sft1 = SFTBlock(32)
        self.dec1 = DSConvBlock(32, 32)

        self.up = nn.Upsample(scale_factor=2, mode="nearest")
        self.relu = nn.ReLU(inplace=True)

        # Decomposed head
        self.head = DecomposedHead(in_ch=32)

    @staticmethod
    def sobel_input(rgb: torch.Tensor) -> torch.Tensor:
        """Compute Sobel edge magnitude and cat as 4th channel.

        Input: (B, 3, H, W) RGB [0,1]
        Output: (B, 4, H, W) RGB + edges
        """
        gray = rgb.mean(dim=1, keepdim=True)
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
                                dtype=rgb.dtype, device=rgb.device).view(1, 1, 3, 3)
        sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]],
                                dtype=rgb.dtype, device=rgb.device).view(1, 1, 3, 3)
        gx = F.conv2d(gray, sobel_x, padding=1)
        gy = F.conv2d(gray, sobel_y, padding=1)
        edges = torch.sqrt(gx * gx + gy * gy + 1e-8)
        # Normalize to [0, 1] range
        edges = edges / (edges.amax(dim=(2, 3), keepdim=True) + 1e-8)
        return torch.cat([rgb, edges], dim=1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Prepend Sobel channel if input is 3ch
        if x.shape[1] == 3:
            x = self.sobel_input(x)

        # Encoder
        e1 = self.enc1(x)                          # H×W×32
        e2 = self.enc2_se(self.enc2(self.pool(e1))) # H/2×W/2×64
        e3 = self.enc3_se(self.enc3(self.pool(e2))) # H/4×W/4×96

        # Dilated conv for expanded receptive field
        e3 = self.dilated(e3)                       # RF +8px → ~28px total

        # Bottleneck + texture injection
        b = self.bottleneck(self.pool(e3))          # H/8×W/8×128
        b = self.texture(b)

        # Decoder with SFT modulation
        d3 = self.relu(self.dec3_proj_bn(self.dec3_proj(self.up(b))))  # H/4×W/4×96
        d3 = self.sft3(d3, e3)
        d3 = self.dec3(d3)

        d2 = self.relu(self.dec2_proj_bn(self.dec2_proj(self.up(d3)))) # H/2×W/2×64
        d2 = self.sft2(d2, e2)
        d2 = self.dec2(d2)

        d1 = self.relu(self.dec1_proj_bn(self.dec1_proj(self.up(d2)))) # H×W×32
        d1 = self.sft1(d1, e1)
        d1 = self.dec1(d1)

        return self.head(d1)  # (output_3ch, line_mask, tone_map)


class LightAttentionBlock(nn.Module):
    """Lightweight spatial self-attention with separate Q/K + positional embedding.

    Designed for bottleneck use at low spatial resolution (32×32).
    Separate Q and K projections for richer attention patterns.
    Learnable 2D positional embedding for spatial awareness.
    """

    def __init__(self, dim: int, heads: int = 4, max_spatial: int = 32):
        super().__init__()
        assert dim % heads == 0
        self.heads = heads
        self.head_dim = dim // heads
        self.scale = self.head_dim ** -0.5

        self.norm1 = nn.BatchNorm2d(dim)
        self.q = nn.Conv2d(dim, dim, 1, bias=True)
        self.k = nn.Conv2d(dim, dim, 1, bias=True)
        self.v = nn.Conv2d(dim, dim, 1, bias=True)
        self.proj = nn.Conv2d(dim, dim, 1, bias=True)

        # Factored 1D positional embeddings (much smaller than 2D)
        self.pos_h = nn.Parameter(torch.zeros(1, dim, max_spatial, 1))
        self.pos_w = nn.Parameter(torch.zeros(1, dim, 1, max_spatial))
        nn.init.trunc_normal_(self.pos_h, std=0.02)
        nn.init.trunc_normal_(self.pos_w, std=0.02)

        self.norm2 = nn.BatchNorm2d(dim)
        self.dw = nn.Conv2d(dim, dim, 3, padding=1, groups=dim, bias=True)
        self.pw = nn.Conv2d(dim, dim, 1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        N = H * W

        # Add factored positional embedding
        ph = self.pos_h[:, :, :H, :] if self.pos_h.shape[2] >= H else \
             F.interpolate(self.pos_h, size=(H, 1), mode="bilinear", align_corners=False)
        pw = self.pos_w[:, :, :, :W] if self.pos_w.shape[3] >= W else \
             F.interpolate(self.pos_w, size=(1, W), mode="bilinear", align_corners=False)

        z = self.norm1(x) + ph + pw

        # Self-attention with separate Q and K
        q = self.q(z).reshape(B, self.heads, self.head_dim, N).permute(0, 1, 3, 2)
        k = self.k(z).reshape(B, self.heads, self.head_dim, N).permute(0, 1, 3, 2)
        v = self.v(z).reshape(B, self.heads, self.head_dim, N).permute(0, 1, 3, 2)

        attn = (q @ k.transpose(-2, -1)) * self.scale  # (B, h, N, N)
        attn = attn.softmax(dim=-1)
        out = (attn @ v).permute(0, 1, 3, 2).reshape(B, C, H, W)
        x = x + self.proj(out)

        # Local + channel mixing (DWConv FFN)
        z = self.norm2(x)
        x = x + self.pw(F.relu(self.dw(z)))

        return x


class SwinWindowAttentionBlock(nn.Module):
    """Shifted-window self-attention (Liu et al. 2021) for image-to-image tasks.

    Scale-invariant: attention is computed inside fixed-size windows (w×w), so the
    compute is O(N) instead of O(N²). Position is encoded through a learnable
    **relative** position bias indexed by (Δrow, Δcol) inside the window — this bias
    does not depend on absolute image size, so the block works unchanged at any
    bottleneck shape. Between layers the windows are shifted by w/2 so information
    leaks across window boundaries (SW-MSA).

    Args:
        dim:      number of channels
        heads:    attention heads (dim must be divisible)
        window:   window size (default 8 — divides 32, 64, most bottleneck shapes)
        shift:    shift offset (0 = W-MSA, window//2 = SW-MSA). Default window//2 if shift==-1.
    """

    def __init__(self, dim: int, heads: int = 4, window: int = 8, shift: int = -1):
        super().__init__()
        assert dim % heads == 0
        self.heads    = heads
        self.head_dim = dim // heads
        self.scale    = self.head_dim ** -0.5
        self.window   = window
        self.shift    = (window // 2) if shift == -1 else shift

        self.norm1 = nn.GroupNorm(1, dim)         # simple LayerNorm-equiv, spatial-agnostic
        self.qkv   = nn.Conv2d(dim, dim * 3, 1, bias=True)
        self.proj  = nn.Conv2d(dim, dim, 1, bias=True)

        # Relative position bias: (2w-1)² entries, indexed by (Δy+w-1, Δx+w-1).
        self.rel_bias = nn.Parameter(
            torch.zeros((2 * window - 1) * (2 * window - 1), heads))
        nn.init.trunc_normal_(self.rel_bias, std=0.02)

        # Precompute relative index table (w², w²) → flat index into rel_bias.
        coords = torch.stack(torch.meshgrid(
            torch.arange(window), torch.arange(window), indexing="ij"))  # (2, w, w)
        coords = coords.flatten(1)                                        # (2, w²)
        rel    = coords[:, :, None] - coords[:, None, :]                  # (2, w², w²)
        rel    = rel.permute(1, 2, 0).contiguous()                        # (w², w², 2)
        rel[:, :, 0] += window - 1
        rel[:, :, 1] += window - 1
        rel_idx = rel[:, :, 0] * (2 * window - 1) + rel[:, :, 1]          # (w², w²)
        self.register_buffer("rel_idx", rel_idx.view(-1), persistent=False)

        self.norm2 = nn.GroupNorm(1, dim)
        self.dw    = nn.Conv2d(dim, dim, 3, padding=1, groups=dim, bias=True)
        self.pw    = nn.Conv2d(dim, dim, 1, bias=True)

    def _pad_to_window(self, x: torch.Tensor):
        B, C, H, W = x.shape
        w = self.window
        pad_h = (w - H % w) % w
        pad_w = (w - W % w) % w
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h))
        return x, H, W, pad_h, pad_w

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut = x
        x = self.norm1(x)
        x, H, W, pad_h, pad_w = self._pad_to_window(x)
        B, C, Hp, Wp = x.shape
        w = self.window

        if self.shift > 0:
            x = torch.roll(x, shifts=(-self.shift, -self.shift), dims=(2, 3))

        qkv = self.qkv(x)                                                # (B, 3C, Hp, Wp)
        qkv = qkv.reshape(B, 3, self.heads, self.head_dim, Hp, Wp)
        q, k, v = qkv.unbind(dim=1)                                      # (B, heads, head_dim, Hp, Wp)

        # Window partition: (B, heads, head_dim, Hp/w, w, Wp/w, w) → (B·nw, heads, w², head_dim)
        def to_windows(t):
            t = t.reshape(B, self.heads, self.head_dim,
                          Hp // w, w, Wp // w, w)
            t = t.permute(0, 3, 5, 1, 4, 6, 2).contiguous()              # (B, nH, nW, heads, w, w, head_dim)
            t = t.reshape(B * (Hp // w) * (Wp // w), self.heads, w * w, self.head_dim)
            return t

        qw = to_windows(q)
        kw = to_windows(k)
        vw = to_windows(v)

        attn = (qw @ kw.transpose(-2, -1)) * self.scale                   # (B·nw, heads, w², w²)
        bias = self.rel_bias[self.rel_idx].view(w * w, w * w, self.heads).permute(2, 0, 1)
        attn = attn + bias.unsqueeze(0)
        attn = attn.softmax(dim=-1)

        out = (attn @ vw)                                                 # (B·nw, heads, w², head_dim)
        # Undo partition.
        out = out.reshape(B, Hp // w, Wp // w, self.heads, w, w, self.head_dim)
        out = out.permute(0, 3, 6, 1, 4, 2, 5).contiguous()               # (B, heads, head_dim, nH, w, nW, w)
        out = out.reshape(B, C, Hp, Wp)

        if self.shift > 0:
            out = torch.roll(out, shifts=(self.shift, self.shift), dims=(2, 3))

        if pad_h or pad_w:
            out = out[:, :, :H, :W]

        x = shortcut + self.proj(out)

        # DWConv FFN
        z = self.norm2(x)
        x = x + self.pw(F.relu(self.dw(z)))
        return x


class AdaLN(nn.Module):
    """Adaptive Layer Normalization: style token modulates features via affine transform.

    Given style embedding s (dim,), produces per-channel gamma and beta:
        out = gamma * GroupNorm(x) + beta
    """

    def __init__(self, dim: int, n_groups: int = 8):
        super().__init__()
        self.norm = nn.GroupNorm(n_groups, dim)
        self.proj = nn.Linear(dim, dim * 2)  # gamma + beta

    def forward(self, x: torch.Tensor, style: torch.Tensor) -> torch.Tensor:
        # style: (B, dim) or (dim,)
        params = self.proj(style)  # (B, dim*2) or (dim*2,)
        if params.dim() == 1:
            params = params.unsqueeze(0)
        gamma, beta = params.chunk(2, dim=-1)
        # Reshape for spatial broadcast: (B, dim, 1, 1)
        gamma = gamma.unsqueeze(-1).unsqueeze(-1) + 1.0  # center at 1.0
        beta = beta.unsqueeze(-1).unsqueeze(-1)
        return gamma * self.norm(x) + beta


class FreqMod(nn.Module):
    """Frequency Modulation block — like SE but uses both low-freq and high-freq statistics.

    Splits input into low-freq (avg pool) and high-freq (residual),
    computes per-channel gating based on both frequency bands.
    ~5K params for dim=80.
    """

    def __init__(self, dim: int, reduction: int = 4):
        super().__init__()
        self.pool = nn.AvgPool2d(5, stride=1, padding=2)
        mid = dim // reduction
        self.fc = nn.Sequential(
            nn.Linear(dim * 2, mid),
            nn.ReLU(inplace=True),
            nn.Linear(mid, dim),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        low = self.pool(x)
        high = (x - low).abs()
        low_stat = low.mean(dim=(2, 3))   # (B, C)
        high_stat = high.mean(dim=(2, 3)) # (B, C)
        gate = self.fc(torch.cat([low_stat, high_stat], dim=1))  # (B, C)
        return x * gate.unsqueeze(-1).unsqueeze(-1)


class MangaNetV4(nn.Module):
    """
    V4: Hybrid CNN + Bottleneck Attention + Style Tokens.

    Key features:
    1. Channels: 32/56/80, bottleneck 80
    2. Bottleneck: DSConvBlock + 2× LightAttentionBlock (separate Q/K, positional embed)
    3. Style tokens: 8 learnable tokens (dim=80), AdaLN modulation after attention
       - Training: random token per sample
       - Inference: user selects style (clean lines, heavy hatching, etc.)
    4. Skip projections + SFT decoder
    5. Decomposed head (line + tone)

    ~155K params
    """

    N_STYLES = 8
    STYLE_NAMES = [
        "clean_lines", "heavy_ink", "screentone", "hatching",
        "spot_blacks", "soft_shading", "minimal", "detailed",
    ]

    def __init__(self, n_styles: int = 8, n_attn_blocks: int = 2):
        super().__init__()
        self.n_styles = n_styles
        bn_dim = 80

        # Encoder: 4ch input (RGB + Sobel)
        self.enc1 = DSConvBlock(4, 32)
        self.enc2 = DSConvBlock(32, 56)
        self.enc2_se = SEBlock(56, reduction=4)
        self.enc3 = DSConvBlock(56, 80)
        self.enc3_se = SEBlock(80, reduction=4)
        self.pool = nn.MaxPool2d(2, 2)

        # Dilated conv for expanded receptive field
        self.dilated = DilatedDSConv(80, dilation=2)

        # Bottleneck: DSConv + Attention
        self.bottleneck = DSConvBlock(80, bn_dim)
        self.attn_blocks = nn.ModuleList([
            LightAttentionBlock(bn_dim, heads=4) for _ in range(n_attn_blocks)
        ])

        # Style tokens + AdaLN
        self.style_tokens = nn.Parameter(torch.randn(n_styles, bn_dim) * 0.02)
        self.adaln = AdaLN(bn_dim)

        # Skip projections: adapt encoder channels to decoder channels
        self.skip3_proj = nn.Conv2d(80, 56, 1, bias=True)
        self.skip2_proj = nn.Conv2d(56, 32, 1, bias=True)

        # Decoder with SFT modulation
        # Stage 3: 80→56
        self.dec3_proj = nn.Conv2d(bn_dim, 56, 1, bias=True)
        self.dec3_proj_bn = nn.BatchNorm2d(56)
        self.sft3 = SFTBlock(56)
        self.dec3 = DSConvBlock(56, 56)

        # Stage 2: 56→32
        self.dec2_proj = nn.Conv2d(56, 32, 1, bias=True)
        self.dec2_proj_bn = nn.BatchNorm2d(32)
        self.sft2 = SFTBlock(32)
        self.dec2 = DSConvBlock(32, 32)

        # Stage 1: 32→32
        self.dec1_proj = nn.Conv2d(32, 32, 1, bias=True)
        self.dec1_proj_bn = nn.BatchNorm2d(32)
        self.sft1 = SFTBlock(32)
        self.dec1 = DSConvBlock(32, 32)

        self.up = nn.Upsample(scale_factor=2, mode="nearest")
        self.relu = nn.ReLU(inplace=True)

        # Decomposed head
        self.head = DecomposedHead(in_ch=32)

    @staticmethod
    def sobel_input(rgb: torch.Tensor) -> torch.Tensor:
        """Compute Sobel edge magnitude and cat as 4th channel."""
        gray = rgb.mean(dim=1, keepdim=True)
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
                                dtype=rgb.dtype, device=rgb.device).view(1, 1, 3, 3)
        sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]],
                                dtype=rgb.dtype, device=rgb.device).view(1, 1, 3, 3)
        gx = F.conv2d(gray, sobel_x, padding=1)
        gy = F.conv2d(gray, sobel_y, padding=1)
        edges = torch.sqrt(gx * gx + gy * gy + 1e-8)
        edges = edges / (edges.amax(dim=(2, 3), keepdim=True) + 1e-8)
        return torch.cat([rgb, edges], dim=1)

    def forward(self, x: torch.Tensor, style_idx: int | None = None
                ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Prepend Sobel channel if input is 3ch
        if x.shape[1] == 3:
            x = self.sobel_input(x)

        B = x.shape[0]

        # Select style token
        if style_idx is not None:
            style = self.style_tokens[style_idx]  # (dim,)
        else:
            # Training: random style per sample
            idx = torch.randint(self.n_styles, (B,), device=x.device)
            style = self.style_tokens[idx]  # (B, dim)

        # Encoder
        e1 = self.enc1(x)                           # H×W×32
        e2 = self.enc2_se(self.enc2(self.pool(e1)))  # H/2×W/2×56
        e3 = self.enc3_se(self.enc3(self.pool(e2)))  # H/4×W/4×80
        e3 = self.dilated(e3)                        # RF +8px

        # Bottleneck with spatial attention + style modulation
        b = self.bottleneck(self.pool(e3))           # H/8×W/8×80
        for attn in self.attn_blocks:
            b = attn(b)
        b = self.adaln(b, style)                     # style-conditioned AdaLN

        # Decoder with SFT modulation + skip projections
        d3 = self.relu(self.dec3_proj_bn(self.dec3_proj(self.up(b))))  # H/4×W/4×56
        d3 = self.sft3(d3, self.skip3_proj(e3))
        d3 = self.dec3(d3)

        d2 = self.relu(self.dec2_proj_bn(self.dec2_proj(self.up(d3))))  # H/2×W/2×32
        d2 = self.sft2(d2, self.skip2_proj(e2))
        d2 = self.dec2(d2)

        d1 = self.relu(self.dec1_proj_bn(self.dec1_proj(self.up(d2))))  # H×W×32
        d1 = self.sft1(d1, e1)  # enc1=32ch, dec1=32ch — no projection needed
        d1 = self.dec1(d1)

        return self.head(d1)  # (output_3ch, line_mask, tone_map)


class MangaNetV5(nn.Module):
    """
    V5: Improved training + architectural upgrade over V4.

    Key changes from V4:
    1. 6ch input: RGB(3) + Sobel(1) + Laplacian(1) + LocalContrast(1)
    2. FreqMod in bottleneck (replaces simple SE — sees both low+high freq)
    3. SE blocks in decoder stages (dec3, dec2, dec1)
    4. Double dilation in encoder: dilation=2 + dilation=4
    5. Deep supervision (train only): aux DecomposedHead at H/2 and H/4

    ~200K params (inference), same as V4 at inference.
    """

    N_STYLES = 8
    STYLE_NAMES = [
        "clean_lines", "heavy_ink", "screentone", "hatching",
        "spot_blacks", "soft_shading", "minimal", "detailed",
    ]

    def __init__(self, n_styles: int = 8, n_attn_blocks: int = 2):
        super().__init__()
        self.n_styles = n_styles
        bn_dim = 80

        # Encoder: 6ch input (RGB + Sobel + Laplacian + LocalContrast)
        self.enc1 = DSConvBlock(6, 32)
        self.enc2 = DSConvBlock(32, 56)
        self.enc2_se = SEBlock(56, reduction=4)
        self.enc3 = DSConvBlock(56, 80)
        self.enc3_se = SEBlock(80, reduction=4)
        self.pool = nn.MaxPool2d(2, 2)

        # Double dilation for expanded receptive field
        self.dilated1 = DilatedDSConv(80, dilation=2)   # +8px RF
        self.dilated2 = DilatedDSConv(80, dilation=4)   # +16px RF

        # Bottleneck: DSConv + Attention + FreqMod
        self.bottleneck = DSConvBlock(80, bn_dim)
        self.attn_blocks = nn.ModuleList([
            LightAttentionBlock(bn_dim, heads=4) for _ in range(n_attn_blocks)
        ])

        # Style tokens + AdaLN
        self.style_tokens = nn.Parameter(torch.randn(n_styles, bn_dim) * 0.02)
        self.adaln = AdaLN(bn_dim)

        # FreqMod after AdaLN
        self.freqmod = FreqMod(bn_dim, reduction=4)

        # Skip projections: adapt encoder channels to decoder channels
        self.skip3_proj = nn.Conv2d(80, 56, 1, bias=True)
        self.skip2_proj = nn.Conv2d(56, 32, 1, bias=True)

        # Decoder with SFT modulation + SE blocks
        # Stage 3: 80→56
        self.dec3_proj = nn.Conv2d(bn_dim, 56, 1, bias=True)
        self.dec3_proj_bn = nn.BatchNorm2d(56)
        self.sft3 = SFTBlock(56)
        self.dec3 = DSConvBlock(56, 56)
        self.dec3_se = SEBlock(56, reduction=4)

        # Stage 2: 56→32
        self.dec2_proj = nn.Conv2d(56, 32, 1, bias=True)
        self.dec2_proj_bn = nn.BatchNorm2d(32)
        self.sft2 = SFTBlock(32)
        self.dec2 = DSConvBlock(32, 32)
        self.dec2_se = SEBlock(32, reduction=4)

        # Stage 1: 32→32
        self.dec1_proj = nn.Conv2d(32, 32, 1, bias=True)
        self.dec1_proj_bn = nn.BatchNorm2d(32)
        self.sft1 = SFTBlock(32)
        self.dec1 = DSConvBlock(32, 32)
        self.dec1_se = SEBlock(32, reduction=4)

        self.up = nn.Upsample(scale_factor=2, mode="nearest")
        self.relu = nn.ReLU(inplace=True)

        # Main decomposed head (full resolution)
        self.head = DecomposedHead(in_ch=32)

        # Deep supervision heads (train only) — at H/2 and H/4
        self.aux_head_half = DecomposedHead(in_ch=32)    # dec2 output (H/2)
        self.aux_head_quarter = DecomposedHead(in_ch=56)  # dec3 output (H/4)

    @staticmethod
    def preprocess_input(rgb: torch.Tensor) -> torch.Tensor:
        """Compute 6-channel input: RGB + Sobel + Laplacian + LocalContrast.

        Input: (B, 3, H, W) RGB [0,1]
        Output: (B, 6, H, W)
        """
        gray = rgb.mean(dim=1, keepdim=True)

        # Sobel edges
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
                                dtype=rgb.dtype, device=rgb.device).view(1, 1, 3, 3)
        sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]],
                                dtype=rgb.dtype, device=rgb.device).view(1, 1, 3, 3)
        gx = F.conv2d(gray, sobel_x, padding=1)
        gy = F.conv2d(gray, sobel_y, padding=1)
        edges = torch.sqrt(gx * gx + gy * gy + 1e-8)
        edges = edges / (edges.amax(dim=(2, 3), keepdim=True) + 1e-8)

        # Laplacian (2nd order — catches screentone dots and fine hatching)
        lap_k = torch.tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]],
                              dtype=rgb.dtype, device=rgb.device).view(1, 1, 3, 3)
        laplacian = F.conv2d(gray, lap_k, padding=1).abs()
        laplacian = laplacian / (laplacian.amax(dim=(2, 3), keepdim=True) + 1e-8)

        # Local contrast: (pixel - local_mean) / (local_std + eps)
        local_mean = F.avg_pool2d(gray, 5, stride=1, padding=2)
        diff = gray - local_mean
        local_var = F.avg_pool2d(diff * diff, 5, stride=1, padding=2)
        local_contrast = diff / (torch.sqrt(local_var + 1e-6))
        # Normalize to [0, 1]
        lc_min = local_contrast.amin(dim=(2, 3), keepdim=True)
        lc_max = local_contrast.amax(dim=(2, 3), keepdim=True)
        local_contrast = (local_contrast - lc_min) / (lc_max - lc_min + 1e-8)

        return torch.cat([rgb, edges, laplacian, local_contrast], dim=1)

    def forward(self, x: torch.Tensor, style_idx: int | None = None,
                deep_supervision: bool = False
                ) -> tuple[torch.Tensor, ...]:
        """Forward pass.

        Args:
            x: (B, 3, H, W) or (B, 6, H, W) input
            style_idx: style token index (None = random per sample in training)
            deep_supervision: if True, return aux outputs at H/2 and H/4

        Returns:
            Normal: (output_3ch, line_mask, tone_map)
            Deep supervision: (output, line, tone, out_h2, line_h2, tone_h2, out_h4, line_h4, tone_h4)
        """
        # Preprocess to 6ch if needed
        if x.shape[1] == 3:
            x = self.preprocess_input(x)

        B = x.shape[0]

        # Select style token
        if style_idx is not None:
            style = self.style_tokens[style_idx]  # (dim,)
        else:
            idx = torch.randint(self.n_styles, (B,), device=x.device)
            style = self.style_tokens[idx]  # (B, dim)

        # Encoder
        e1 = self.enc1(x)                           # H×W×32
        e2 = self.enc2_se(self.enc2(self.pool(e1)))  # H/2×W/2×56
        e3 = self.enc3_se(self.enc3(self.pool(e2)))  # H/4×W/4×80

        # Double dilation for expanded receptive field
        e3 = self.dilated1(e3)                       # RF +8px
        e3 = self.dilated2(e3)                       # RF +16px

        # Bottleneck with attention + style + FreqMod
        b = self.bottleneck(self.pool(e3))           # H/8×W/8×80
        for attn in self.attn_blocks:
            b = attn(b)
        b = self.adaln(b, style)
        b = self.freqmod(b)

        # Decoder with SFT modulation + SE
        d3 = self.relu(self.dec3_proj_bn(self.dec3_proj(self.up(b))))  # H/4×W/4×56
        d3 = self.sft3(d3, self.skip3_proj(e3))
        d3 = self.dec3_se(self.dec3(d3))

        d2 = self.relu(self.dec2_proj_bn(self.dec2_proj(self.up(d3))))  # H/2×W/2×32
        d2 = self.sft2(d2, self.skip2_proj(e2))
        d2 = self.dec2_se(self.dec2(d2))

        d1 = self.relu(self.dec1_proj_bn(self.dec1_proj(self.up(d2))))  # H×W×32
        d1 = self.sft1(d1, e1)
        d1 = self.dec1_se(self.dec1(d1))

        # Main head (full resolution)
        output, line_mask, tone_map = self.head(d1)

        if deep_supervision:
            out_h2, line_h2, tone_h2 = self.aux_head_half(d2)      # H/2
            out_h4, line_h4, tone_h4 = self.aux_head_quarter(d3)   # H/4
            return (output, line_mask, tone_map,
                    out_h2, line_h2, tone_h2,
                    out_h4, line_h4, tone_h4)

        return output, line_mask, tone_map


class MangaNetV7(nn.Module):
    """V7: V6 architecture with SwinWindowAttentionBlock in place of LightAttention.

    Attention is scale-invariant (fixed 8×8 windows, relative position bias), so
    native-resolution inference produces no positional-encoding artefacts. Compute
    is O(N) in bottleneck pixels instead of O(N²) — important for real-time paths.

    Keeps all V6 extensions: LoRA-aware AdaLN (user-style 9th slot), optional
    V-JEPA/DINOv2 feature distillation via `return_bottleneck=True`. Exact same
    API as V6; only the attention stack differs.
    """

    N_STYLES = 8
    STYLE_NAMES = MangaNetV5.STYLE_NAMES
    USER_STYLE_NAME = "user"

    def __init__(self, n_styles: int = 8, n_attn_blocks: int = 2,
                 lora_rank: int = 4, lora_alpha: float = 1.0,
                 window: int = 8):
        super().__init__()
        self.n_styles = n_styles
        self.lora_rank = lora_rank
        self.lora_alpha = lora_alpha
        self.user_style_active = False
        bn_dim = 80

        self.enc1 = DSConvBlock(6, 32)
        self.enc2 = DSConvBlock(32, 56)
        self.enc2_se = SEBlock(56, reduction=4)
        self.enc3 = DSConvBlock(56, 80)
        self.enc3_se = SEBlock(80, reduction=4)
        self.pool = nn.MaxPool2d(2, 2)

        self.dilated1 = DilatedDSConv(80, dilation=2)
        self.dilated2 = DilatedDSConv(80, dilation=4)

        self.bottleneck = DSConvBlock(80, bn_dim)

        # Swin: alternate regular and shifted windows.
        shifts = [0 if i % 2 == 0 else window // 2 for i in range(n_attn_blocks)]
        self.attn_blocks = nn.ModuleList([
            SwinWindowAttentionBlock(bn_dim, heads=4, window=window, shift=s)
            for s in shifts
        ])

        self.style_tokens = nn.Parameter(torch.randn(n_styles, bn_dim) * 0.02)
        self.adaln = LoRAAdaLN(bn_dim, rank=lora_rank, alpha=lora_alpha)

        self.freqmod = FreqMod(bn_dim, reduction=4)

        self.skip3_proj = nn.Conv2d(80, 56, 1, bias=True)
        self.skip2_proj = nn.Conv2d(56, 32, 1, bias=True)

        self.dec3_proj = nn.Conv2d(bn_dim, 56, 1, bias=True)
        self.dec3_proj_bn = nn.BatchNorm2d(56)
        self.sft3 = SFTBlock(56)
        self.dec3 = DSConvBlock(56, 56)
        self.dec3_se = SEBlock(56, reduction=4)

        self.dec2_proj = nn.Conv2d(56, 32, 1, bias=True)
        self.dec2_proj_bn = nn.BatchNorm2d(32)
        self.sft2 = SFTBlock(32)
        self.dec2 = DSConvBlock(32, 32)
        self.dec2_se = SEBlock(32, reduction=4)

        self.dec1_proj = nn.Conv2d(32, 32, 1, bias=True)
        self.dec1_proj_bn = nn.BatchNorm2d(32)
        self.sft1 = SFTBlock(32)
        self.dec1 = DSConvBlock(32, 32)
        self.dec1_se = SEBlock(32, reduction=4)

        self.up = nn.Upsample(scale_factor=2, mode="nearest")
        self.relu = nn.ReLU(inplace=True)

        self.head = DecomposedHead(in_ch=32)
        self.aux_head_half = DecomposedHead(in_ch=32)
        self.aux_head_quarter = DecomposedHead(in_ch=56)

    @staticmethod
    def preprocess_input(rgb: torch.Tensor) -> torch.Tensor:
        return MangaNetV5.preprocess_input(rgb)

    @staticmethod
    def remap_v6_keys(state: dict) -> dict:
        """Drop V6 attention-specific keys (pos_h/pos_w, light attn norm1) when
        resuming a V6 checkpoint into V7. The rest of the architecture is the
        same — encoder/decoder/AdaLN/FreqMod weights transfer cleanly.
        """
        drop_substrings = ("attn_blocks.",)
        return {k: v for k, v in state.items() if not any(s in k for s in drop_substrings)}

    def enable_user_style(self, init_from_style: int = 0) -> int:
        if self.user_style_active:
            return self.n_styles - 1
        with torch.no_grad():
            init_row = self.style_tokens[init_from_style].detach().clone().unsqueeze(0)
            new_tokens = torch.cat([self.style_tokens.detach(), init_row], dim=0)
        self.style_tokens = nn.Parameter(new_tokens)
        self.n_styles += 1
        for p in self.parameters():
            p.requires_grad = False
        self.style_tokens.requires_grad = True
        self._style_freeze_mask = torch.zeros_like(self.style_tokens)
        self._style_freeze_mask[-1] = 1.0
        self.style_tokens.register_hook(lambda g: g * self._style_freeze_mask.to(g.device))
        self.adaln.proj.lora_A.requires_grad = True
        self.adaln.proj.lora_B.requires_grad = True
        for p in self.adaln.norm.parameters():
            p.requires_grad = True
        self.adaln.set_lora_enabled(True)
        self.user_style_active = True
        return self.n_styles - 1

    def disable_user_style_lora(self) -> None:
        self.adaln.set_lora_enabled(False)

    def trainable_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(self, x: torch.Tensor, style_idx: int | None = None,
                deep_supervision: bool = False,
                return_bottleneck: bool = False):
        if x.shape[1] == 3:
            x = self.preprocess_input(x)

        B = x.shape[0]
        if style_idx is not None:
            style = self.style_tokens[style_idx]
        else:
            idx = torch.randint(self.n_styles, (B,), device=x.device)
            style = self.style_tokens[idx]

        e1 = self.enc1(x)
        e2 = self.enc2_se(self.enc2(self.pool(e1)))
        e3 = self.enc3_se(self.enc3(self.pool(e2)))
        e3 = self.dilated1(e3)
        e3 = self.dilated2(e3)

        b = self.bottleneck(self.pool(e3))
        for attn in self.attn_blocks:
            b = attn(b)
        b = self.adaln(b, style)
        b = self.freqmod(b)
        bottleneck_feat = b

        d3 = self.relu(self.dec3_proj_bn(self.dec3_proj(self.up(b))))
        d3 = self.sft3(d3, self.skip3_proj(e3))
        d3 = self.dec3_se(self.dec3(d3))

        d2 = self.relu(self.dec2_proj_bn(self.dec2_proj(self.up(d3))))
        d2 = self.sft2(d2, self.skip2_proj(e2))
        d2 = self.dec2_se(self.dec2(d2))

        d1 = self.relu(self.dec1_proj_bn(self.dec1_proj(self.up(d2))))
        d1 = self.sft1(d1, e1)
        d1 = self.dec1_se(self.dec1(d1))

        output, line_mask, tone_map = self.head(d1)

        if deep_supervision:
            out_h2, line_h2, tone_h2 = self.aux_head_half(d2)
            out_h4, line_h4, tone_h4 = self.aux_head_quarter(d3)
            if return_bottleneck:
                return (output, line_mask, tone_map,
                        out_h2, line_h2, tone_h2,
                        out_h4, line_h4, tone_h4,
                        bottleneck_feat)
            return (output, line_mask, tone_map,
                    out_h2, line_h2, tone_h2,
                    out_h4, line_h4, tone_h4)

        if return_bottleneck:
            return output, line_mask, tone_map, bottleneck_feat
        return output, line_mask, tone_map


class MangaNetV7Mini(nn.Module):
    """V7Mini: compact sibling of V7 for real-time inference on integrated GPUs.

    Trade-offs vs V7:
      - narrower: 16/24/40 channels (vs 32/56/80)
      - bottleneck 40 dim, **single** Swin block (no shifted pair)
      - no FreqMod, no double-dilated conv, no deep-supervision aux heads
      - LoRA-aware AdaLN retained (so user-style fine-tune still works)
      - 6ch input kept (cheap structural channels are too useful to drop)

    Target: ~80K params, GPU-friendly ops only. Same style token semantics as V6/V7.
    """

    N_STYLES = 8
    STYLE_NAMES = MangaNetV5.STYLE_NAMES

    def __init__(self, n_styles: int = 8, lora_rank: int = 4, window: int = 8):
        super().__init__()
        self.n_styles = n_styles
        bn_dim = 40

        self.enc1 = DSConvBlock(6, 16)
        self.enc2 = DSConvBlock(16, 24)
        self.enc2_se = SEBlock(24, reduction=4)
        self.enc3 = DSConvBlock(24, 40)
        self.enc3_se = SEBlock(40, reduction=4)
        self.pool = nn.MaxPool2d(2, 2)

        self.bottleneck = DSConvBlock(40, bn_dim)
        self.attn = SwinWindowAttentionBlock(bn_dim, heads=4, window=window, shift=0)

        self.style_tokens = nn.Parameter(torch.randn(n_styles, bn_dim) * 0.02)
        self.adaln = LoRAAdaLN(bn_dim, rank=lora_rank, alpha=1.0)

        self.skip3_proj = nn.Conv2d(40, 24, 1, bias=True)
        self.skip2_proj = nn.Conv2d(24, 16, 1, bias=True)

        self.dec3_proj = nn.Conv2d(bn_dim, 24, 1, bias=True)
        self.dec3_proj_bn = nn.BatchNorm2d(24)
        self.dec3 = DSConvBlock(24, 24)

        self.dec2_proj = nn.Conv2d(24, 16, 1, bias=True)
        self.dec2_proj_bn = nn.BatchNorm2d(16)
        self.dec2 = DSConvBlock(16, 16)

        self.dec1_proj = nn.Conv2d(16, 16, 1, bias=True)
        self.dec1_proj_bn = nn.BatchNorm2d(16)
        self.dec1 = DSConvBlock(16, 16)

        self.up = nn.Upsample(scale_factor=2, mode="nearest")
        self.relu = nn.ReLU(inplace=True)

        self.head = DecomposedHead(in_ch=16)

    @staticmethod
    def preprocess_input(rgb: torch.Tensor) -> torch.Tensor:
        return MangaNetV5.preprocess_input(rgb)

    def forward(self, x: torch.Tensor, style_idx: int | None = None,
                return_bottleneck: bool = False):
        if x.shape[1] == 3:
            x = self.preprocess_input(x)

        B = x.shape[0]
        if style_idx is not None:
            style = self.style_tokens[style_idx]
        else:
            idx = torch.randint(self.n_styles, (B,), device=x.device)
            style = self.style_tokens[idx]

        e1 = self.enc1(x)
        e2 = self.enc2_se(self.enc2(self.pool(e1)))
        e3 = self.enc3_se(self.enc3(self.pool(e2)))

        b = self.bottleneck(self.pool(e3))
        b = self.attn(b)
        b = self.adaln(b, style)
        bottleneck_feat = b

        d3 = self.relu(self.dec3_proj_bn(self.dec3_proj(self.up(b))))
        d3 = self.dec3(d3 + self.skip3_proj(e3))

        d2 = self.relu(self.dec2_proj_bn(self.dec2_proj(self.up(d3))))
        d2 = self.dec2(d2 + self.skip2_proj(e2))

        d1 = self.relu(self.dec1_proj_bn(self.dec1_proj(self.up(d2))))
        d1 = self.dec1(d1 + e1)

        output, line_mask, tone_map = self.head(d1)

        if return_bottleneck:
            return output, line_mask, tone_map, bottleneck_feat
        return output, line_mask, tone_map


class LoRALinear(nn.Module):
    """Linear layer with optional low-rank adapter (LoRA).

    y = x W^T + b + scale * (x A^T) B^T

    A ∈ R^{rank × in}, B ∈ R^{out × rank}. A init normal, B init zero → LoRA
    path is a no-op until trained, so adding it to a pretrained layer never
    degrades output at init time.
    """

    def __init__(self, in_features: int, out_features: int, rank: int = 4,
                 alpha: float = 1.0, bias: bool = True):
        super().__init__()
        self.base = nn.Linear(in_features, out_features, bias=bias)
        self.rank = rank
        self.scale = alpha / rank
        self.lora_A = nn.Parameter(torch.randn(rank, in_features) * 0.02)
        self.lora_B = nn.Parameter(torch.zeros(out_features, rank))
        self.lora_enabled = False  # off by default; enabled for user-style only

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if self.lora_enabled:
            delta = F.linear(F.linear(x, self.lora_A), self.lora_B)
            out = out + self.scale * delta
        return out


class LoRAAdaLN(nn.Module):
    """AdaLN with LoRA adapter on the style projection.

    Drop-in replacement for AdaLN. When LoRA is disabled the behavior is
    identical to AdaLN. When enabled, a rank-`r` delta is added to the
    (gamma, beta) projection — this is the user-style adapter path.
    """

    def __init__(self, dim: int, n_groups: int = 8, rank: int = 4, alpha: float = 1.0):
        super().__init__()
        self.norm = nn.GroupNorm(n_groups, dim)
        self.proj = LoRALinear(dim, dim * 2, rank=rank, alpha=alpha)

    def set_lora_enabled(self, enabled: bool) -> None:
        self.proj.lora_enabled = enabled

    def forward(self, x: torch.Tensor, style: torch.Tensor) -> torch.Tensor:
        params = self.proj(style)
        if params.dim() == 1:
            params = params.unsqueeze(0)
        gamma, beta = params.chunk(2, dim=-1)
        gamma = gamma.unsqueeze(-1).unsqueeze(-1) + 1.0
        beta = beta.unsqueeze(-1).unsqueeze(-1)
        return gamma * self.norm(x) + beta


class MangaNetV6(nn.Module):
    """V6: V5-freq architecture + LoRA user-style adapter + V-JEPA distillation hook.

    Inference-equivalent to V5 in the default (frozen LoRA, no user-style) mode.
    The two additions are training-time only:

    1. **LoRA user-style**: `enable_user_style()` adds a 9th style token and
       activates a rank-4 LoRA path on the AdaLN projection. The user fine-tunes
       only the new token + LoRA weights (~5K params) on 3-5 personal examples.
       All other weights stay frozen → no catastrophic forgetting of the 8 base styles.

    2. **V-JEPA distillation**: forward(return_bottleneck=True) exposes the
       post-AdaLN bottleneck features. During training a small adapter projects
       them into V-JEPA latent space for feature-matching loss. This is how we
       extract "-43× data efficiency" from V-JEPA without making the inference
       path depend on a 300M-param ViT. Runtime .lmw file remains ~185K params.

    Export note: the LoRA matrices are always exported; readers that do not
    know the LoRA path can ignore them (base Linear still works).
    """

    N_STYLES = 8
    STYLE_NAMES = [
        "clean_lines", "heavy_ink", "screentone", "hatching",
        "spot_blacks", "soft_shading", "minimal", "detailed",
    ]
    USER_STYLE_NAME = "user"

    def __init__(self, n_styles: int = 8, n_attn_blocks: int = 2,
                 lora_rank: int = 4, lora_alpha: float = 1.0):
        super().__init__()
        self.n_styles = n_styles
        self.lora_rank = lora_rank
        self.lora_alpha = lora_alpha
        self.user_style_active = False
        bn_dim = 80

        # Encoder (same as V5)
        self.enc1 = DSConvBlock(6, 32)
        self.enc2 = DSConvBlock(32, 56)
        self.enc2_se = SEBlock(56, reduction=4)
        self.enc3 = DSConvBlock(56, 80)
        self.enc3_se = SEBlock(80, reduction=4)
        self.pool = nn.MaxPool2d(2, 2)

        self.dilated1 = DilatedDSConv(80, dilation=2)
        self.dilated2 = DilatedDSConv(80, dilation=4)

        self.bottleneck = DSConvBlock(80, bn_dim)
        self.attn_blocks = nn.ModuleList([
            LightAttentionBlock(bn_dim, heads=4) for _ in range(n_attn_blocks)
        ])

        # Style tokens + LoRA-AdaLN (replaces plain AdaLN from V5)
        self.style_tokens = nn.Parameter(torch.randn(n_styles, bn_dim) * 0.02)
        self.adaln = LoRAAdaLN(bn_dim, rank=lora_rank, alpha=lora_alpha)

        self.freqmod = FreqMod(bn_dim, reduction=4)

        self.skip3_proj = nn.Conv2d(80, 56, 1, bias=True)
        self.skip2_proj = nn.Conv2d(56, 32, 1, bias=True)

        self.dec3_proj = nn.Conv2d(bn_dim, 56, 1, bias=True)
        self.dec3_proj_bn = nn.BatchNorm2d(56)
        self.sft3 = SFTBlock(56)
        self.dec3 = DSConvBlock(56, 56)
        self.dec3_se = SEBlock(56, reduction=4)

        self.dec2_proj = nn.Conv2d(56, 32, 1, bias=True)
        self.dec2_proj_bn = nn.BatchNorm2d(32)
        self.sft2 = SFTBlock(32)
        self.dec2 = DSConvBlock(32, 32)
        self.dec2_se = SEBlock(32, reduction=4)

        self.dec1_proj = nn.Conv2d(32, 32, 1, bias=True)
        self.dec1_proj_bn = nn.BatchNorm2d(32)
        self.sft1 = SFTBlock(32)
        self.dec1 = DSConvBlock(32, 32)
        self.dec1_se = SEBlock(32, reduction=4)

        self.up = nn.Upsample(scale_factor=2, mode="nearest")
        self.relu = nn.ReLU(inplace=True)

        self.head = DecomposedHead(in_ch=32)
        self.aux_head_half = DecomposedHead(in_ch=32)
        self.aux_head_quarter = DecomposedHead(in_ch=56)

    @staticmethod
    def preprocess_input(rgb: torch.Tensor) -> torch.Tensor:
        return MangaNetV5.preprocess_input(rgb)

    @staticmethod
    def remap_v5_keys(state: dict) -> dict:
        """Rename V5 state_dict keys so they load into V6's LoRA-wrapped AdaLN."""
        out = {}
        for k, v in state.items():
            if k == "adaln.proj.weight":
                out["adaln.proj.base.weight"] = v
            elif k == "adaln.proj.bias":
                out["adaln.proj.base.bias"] = v
            else:
                out[k] = v
        return out

    def enable_user_style(self, init_from_style: int = 0) -> int:
        """Append a 9th user-style token (init from an existing style) and turn on LoRA.

        Freezes every parameter except:
          - the new user style token row
          - the LoRA matrices on AdaLN.proj
          - AdaLN GroupNorm affine (so the user can still retune normalization slightly)

        Returns the new style_idx.
        """
        if self.user_style_active:
            return self.n_styles - 1

        with torch.no_grad():
            init_row = self.style_tokens[init_from_style].detach().clone().unsqueeze(0)
            new_tokens = torch.cat([self.style_tokens.detach(), init_row], dim=0)
        self.style_tokens = nn.Parameter(new_tokens)
        self.n_styles += 1

        # Freeze everything
        for p in self.parameters():
            p.requires_grad = False
        # Unfreeze: new style row only (slice), LoRA matrices, AdaLN norm affine
        # Freezing a slice is non-trivial — instead we re-parameterize:
        # keep full style_tokens trainable but mask gradient to only the last row.
        self.style_tokens.requires_grad = True
        self._style_freeze_mask = torch.zeros_like(self.style_tokens)
        self._style_freeze_mask[-1] = 1.0
        self.style_tokens.register_hook(lambda g: g * self._style_freeze_mask.to(g.device))

        self.adaln.proj.lora_A.requires_grad = True
        self.adaln.proj.lora_B.requires_grad = True
        for p in self.adaln.norm.parameters():
            p.requires_grad = True

        self.adaln.set_lora_enabled(True)
        self.user_style_active = True
        return self.n_styles - 1

    def disable_user_style_lora(self) -> None:
        """Freeze LoRA path (inference without user adapter)."""
        self.adaln.set_lora_enabled(False)

    def trainable_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(self, x: torch.Tensor, style_idx: int | None = None,
                deep_supervision: bool = False,
                return_bottleneck: bool = False):
        """Forward. Same as V5 plus an optional bottleneck return for distillation."""
        if x.shape[1] == 3:
            x = self.preprocess_input(x)

        B = x.shape[0]

        if style_idx is not None:
            style = self.style_tokens[style_idx]
        else:
            idx = torch.randint(self.n_styles, (B,), device=x.device)
            style = self.style_tokens[idx]

        e1 = self.enc1(x)
        e2 = self.enc2_se(self.enc2(self.pool(e1)))
        e3 = self.enc3_se(self.enc3(self.pool(e2)))
        e3 = self.dilated1(e3)
        e3 = self.dilated2(e3)

        b = self.bottleneck(self.pool(e3))
        for attn in self.attn_blocks:
            b = attn(b)
        b = self.adaln(b, style)
        b = self.freqmod(b)
        bottleneck_feat = b  # (B, 80, H/8, W/8) — exposed for V-JEPA distillation

        d3 = self.relu(self.dec3_proj_bn(self.dec3_proj(self.up(b))))
        d3 = self.sft3(d3, self.skip3_proj(e3))
        d3 = self.dec3_se(self.dec3(d3))

        d2 = self.relu(self.dec2_proj_bn(self.dec2_proj(self.up(d3))))
        d2 = self.sft2(d2, self.skip2_proj(e2))
        d2 = self.dec2_se(self.dec2(d2))

        d1 = self.relu(self.dec1_proj_bn(self.dec1_proj(self.up(d2))))
        d1 = self.sft1(d1, e1)
        d1 = self.dec1_se(self.dec1(d1))

        output, line_mask, tone_map = self.head(d1)

        if deep_supervision:
            out_h2, line_h2, tone_h2 = self.aux_head_half(d2)
            out_h4, line_h4, tone_h4 = self.aux_head_quarter(d3)
            if return_bottleneck:
                return (output, line_mask, tone_map,
                        out_h2, line_h2, tone_h2,
                        out_h4, line_h4, tone_h4,
                        bottleneck_feat)
            return (output, line_mask, tone_map,
                    out_h2, line_h2, tone_h2,
                    out_h4, line_h4, tone_h4)

        if return_bottleneck:
            return output, line_mask, tone_map, bottleneck_feat
        return output, line_mask, tone_map


class VJepaDistiller(nn.Module):
    """Loads a frozen self-supervised ViT encoder (V-JEPA2 or DINOv2 fallback) and
    produces per-image latent features for distillation.

    Tries Hugging Face `facebook/vjepa2-vitl-fpc64-256` first; on failure falls back to
    torch.hub DINOv2 (`dinov2_vits14`). Both produce (B, D) CLS/global features that the
    student's small adapter is trained to match. Training-time only — never shipped in `.lmw`.
    """

    def __init__(self, device: str | torch.device = "cpu", prefer: str = "auto"):
        super().__init__()
        self.device_ = torch.device(device)
        self.backend = None
        self.model = None
        self.feat_dim = 0
        self._img_size = 224
        self._mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        self._std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

        order = ["vjepa", "dinov2"] if prefer == "auto" else [prefer]
        errors = []
        for choice in order:
            try:
                if choice == "vjepa":
                    from transformers import AutoModel
                    m = AutoModel.from_pretrained(
                        "facebook/vjepa2-vitl-fpc64-256", trust_remote_code=True
                    )
                    self.model = m.eval().to(self.device_)
                    self.backend = "vjepa2"
                    cfg = getattr(m, "config", None)
                    self.feat_dim = int(getattr(cfg, "hidden_size", 1024)) if cfg else 1024
                    self._img_size = 256
                    break
                if choice == "dinov2":
                    m = torch.hub.load("facebookresearch/dinov2",
                                       "dinov2_vits14", trust_repo=True)
                    self.model = m.eval().to(self.device_)
                    self.backend = "dinov2_vits14"
                    self.feat_dim = 384
                    self._img_size = 224
                    break
            except Exception as e:
                errors.append(f"{choice}: {e}")

        if self.model is None:
            raise RuntimeError(
                "V-JEPA distiller could not load any teacher. Tried:\n"
                + "\n".join(errors)
            )

        for p in self.model.parameters():
            p.requires_grad = False

    @torch.no_grad()
    def extract(self, rgb: torch.Tensor) -> torch.Tensor:
        """rgb in [0,1], (B,3,H,W). Returns (B, feat_dim)."""
        if rgb.shape[-1] != self._img_size:
            rgb = F.interpolate(rgb, size=self._img_size, mode="bilinear",
                                align_corners=False)
        rgb = (rgb - self._mean.to(rgb.device)) / self._std.to(rgb.device)
        if self.backend == "dinov2_vits14":
            return self.model(rgb)  # (B, 384)
        # vjepa2: returns last_hidden_state (B, T, D); average pool spatial tokens
        out = self.model(pixel_values=rgb)
        h = getattr(out, "last_hidden_state", out)
        return h.mean(dim=1)


class VJepaAdapter(nn.Module):
    """Tiny MLP adapter: projects student bottleneck features (B, C, H, W) to teacher's (B, D).

    Global-average-pools the spatial dims, then 2-layer MLP. ~20K params for C=80, D=384.
    """

    def __init__(self, in_channels: int, out_dim: int, hidden: int = 128):
        super().__init__()
        self.fc1 = nn.Linear(in_channels, hidden)
        self.fc2 = nn.Linear(hidden, out_dim)

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        pooled = feat.mean(dim=(2, 3))  # (B, C)
        return self.fc2(F.relu(self.fc1(pooled)))


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


if __name__ == "__main__":
    m = DSUNetSE(out_channels=3)
    print(f"DSUNetSE params: {count_params(m):,}")

    cg = CharGridNet()
    print(f"CharGridNet params: {count_params(cg):,}")

    x = torch.randn(1, 3, 128, 128)
    y = m(x)
    print(f"DSUNetSE output: {y.shape}")
    g, c, o = cg(x)
    print(f"CharGridNet glyph: {g.shape}, color: {c.shape}, orient: {o.shape}")

    pa = PixelArtNet()
    print(f"PixelArtNet params: {count_params(pa):,}")
    out = pa(x)
    for k, v in out.items():
        print(f"  {k}: {v.shape}")

    x256 = torch.randn(1, 3, 256, 256)

    mg3 = MangaNetV3()
    print(f"MangaNetV3 params: {count_params(mg3):,}")
    out, line, tone = mg3(x256)
    print(f"MangaNetV3 output: {out.shape}, line: {line.shape}, tone: {tone.shape}")

    mg4 = MangaNetV4()
    print(f"MangaNetV4 params: {count_params(mg4):,}")
    out, line, tone = mg4(x256)
    print(f"MangaNetV4 output: {out.shape}, line: {line.shape}, tone: {tone.shape}")

    mg5 = MangaNetV5()
    print(f"MangaNetV5 params: {count_params(mg5):,}")
    out, line, tone = mg5(x256)
    print(f"MangaNetV5 output: {out.shape}, line: {line.shape}, tone: {tone.shape}")
    # Deep supervision
    results = mg5(x256, deep_supervision=True)
    print(f"MangaNetV5 deep supervision: {len(results)} tensors")
    for i, r in enumerate(results):
        print(f"  [{i}]: {r.shape}")

    mg6 = MangaNetV6()
    print(f"MangaNetV6 params (base): {count_params(mg6):,}")
    out, line, tone = mg6(x256)
    print(f"MangaNetV6 output: {out.shape}, line: {line.shape}, tone: {tone.shape}")
    # Bottleneck feature return
    out, line, tone, feat = mg6(x256, return_bottleneck=True)
    print(f"MangaNetV6 bottleneck feat: {feat.shape}")
    # User-style activation
    new_idx = mg6.enable_user_style(init_from_style=2)
    print(f"MangaNetV6 user-style enabled, idx={new_idx}, trainable: {mg6.trainable_params():,}")
    out2, _, _ = mg6(x256, style_idx=new_idx)
    print(f"  user-style forward: {out2.shape}")

    adapter = VJepaAdapter(in_channels=80, out_dim=384)
    proj = adapter(feat)
    print(f"VJepaAdapter out: {proj.shape}")
