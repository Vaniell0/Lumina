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


class MangaNet(nn.Module):
    """
    DSUNetSE with scalable channels for manga style.

    width=1.0 → channels [24, 48, 96, 128] → ~141K params (full)
    width=0.5 → channels [12, 24, 48, 64]  → ~36K params (fast ablation)

    Input:  (B, 3, 256, 256)
    Output: (B, out_channels, 256, 256)
    """

    def __init__(self, out_channels: int = 3, width: float = 1.0):
        super().__init__()
        self.out_channels = out_channels
        self.width = width
        c = [int(x * width) for x in [24, 48, 96, 128]]

        # Encoder
        self.enc1 = DSConvBlock(3, c[0])
        self.enc2 = DSConvBlock(c[0], c[1])
        self.enc3 = DSConvBlock(c[1], c[2])
        self.pool = nn.MaxPool2d(2, 2)

        # Bottleneck
        self.bottleneck = BottleneckBlock(c[2], c[3], se_reduction=4)

        # Decoder
        self.dec3_reduce = nn.Conv2d(c[3] + c[2], c[2], 1, bias=True)
        self.dec3_reduce_bn = nn.BatchNorm2d(c[2])
        self.dec3 = DSConvBlock(c[2], c[2])

        self.dec2_reduce = nn.Conv2d(c[2] + c[1], c[1], 1, bias=True)
        self.dec2_reduce_bn = nn.BatchNorm2d(c[1])
        self.dec2 = DSConvBlock(c[1], c[1])

        self.dec1_reduce = nn.Conv2d(c[1] + c[0], c[0], 1, bias=True)
        self.dec1_reduce_bn = nn.BatchNorm2d(c[0])
        self.dec1 = DSConvBlock(c[0], c[0])

        self.up = nn.Upsample(scale_factor=2, mode="nearest")
        self.relu = nn.ReLU(inplace=True)

        # Learnable skip gates — control how much encoder info passes through
        self.skip_gate3 = nn.Parameter(torch.ones(1, c[2], 1, 1))
        self.skip_gate2 = nn.Parameter(torch.ones(1, c[1], 1, 1))
        self.skip_gate1 = nn.Parameter(torch.ones(1, c[0], 1, 1))

        # Output head — SoftThreshold instead of plain Sigmoid
        self.head_conv = nn.Conv2d(c[0], out_channels, 1, bias=True)
        self.head_act = SoftThreshold(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Encoder
        e1 = self.enc1(x)                    # 256×256×24
        e2 = self.enc2(self.pool(e1))        # 128×128×48
        e3 = self.enc3(self.pool(e2))        # 64×64×96

        # Bottleneck
        b = self.bottleneck(self.pool(e3))   # 32×32×128

        # Decoder with gated skip connections
        u3 = torch.cat([self.up(b), e3 * self.skip_gate3.sigmoid()], dim=1)
        d3 = self.relu(self.dec3_reduce_bn(self.dec3_reduce(u3)))
        d3 = self.dec3(d3)                                 # 64×64×96

        u2 = torch.cat([self.up(d3), e2 * self.skip_gate2.sigmoid()], dim=1)
        d2 = self.relu(self.dec2_reduce_bn(self.dec2_reduce(u2)))
        d2 = self.dec2(d2)                                 # 128×128×48

        u1 = torch.cat([self.up(d2), e1 * self.skip_gate1.sigmoid()], dim=1)
        d1 = self.relu(self.dec1_reduce_bn(self.dec1_reduce(u1)))
        d1 = self.dec1(d1)                                 # 256×256×24

        return self.head_act(self.head_conv(d1))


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
    """Lightweight spatial self-attention (~27K params at dim=80).

    Shared Q=K projection, DWConv+PW FFN substitute.
    Designed for bottleneck use at low spatial resolution (32×32).
    """

    def __init__(self, dim: int, heads: int = 4):
        super().__init__()
        assert dim % heads == 0
        self.heads = heads
        self.head_dim = dim // heads
        self.scale = self.head_dim ** -0.5

        self.norm1 = nn.BatchNorm2d(dim)
        self.qk = nn.Conv2d(dim, dim, 1, bias=True)    # shared Q=K
        self.v = nn.Conv2d(dim, dim, 1, bias=True)
        self.proj = nn.Conv2d(dim, dim, 1, bias=True)

        self.norm2 = nn.BatchNorm2d(dim)
        self.dw = nn.Conv2d(dim, dim, 3, padding=1, groups=dim, bias=True)
        self.pw = nn.Conv2d(dim, dim, 1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        N = H * W

        # Self-attention with shared Q=K
        z = self.norm1(x)
        q = self.qk(z).reshape(B, self.heads, self.head_dim, N).permute(0, 1, 3, 2)
        k = q  # shared Q=K
        v = self.v(z).reshape(B, self.heads, self.head_dim, N).permute(0, 1, 3, 2)

        attn = (q @ k.transpose(-2, -1)) * self.scale  # (B, h, N, N)
        attn = attn.softmax(dim=-1)
        out = (attn @ v).permute(0, 1, 3, 2).reshape(B, C, H, W)
        x = x + self.proj(out)

        # Local + channel mixing (DWConv FFN)
        z = self.norm2(x)
        x = x + self.pw(F.relu(self.dw(z)))

        return x


class MangaNetV4(nn.Module):
    """
    V4: Hybrid CNN + Bottleneck Attention.

    Changes from V3:
    1. Narrower channels: 32/56/80 (was 32/64/96) — fits attention budget
    2. Bottleneck: DSConvBlock(80→80) + 2× LightAttentionBlock
       - Replaces SE + TextureInject with true spatial self-attention
       - Global context at 32×32 resolution (1024 tokens)
    3. Skip projections: enc features projected to match narrower decoder
    4. Decoder: 56/32/32 (narrower to compensate for attention params)

    ~152K params (budget 150K)
    """

    def __init__(self):
        super().__init__()
        # Encoder: 4ch input (RGB + Sobel)
        self.enc1 = DSConvBlock(4, 32)
        self.enc2 = DSConvBlock(32, 56)
        self.enc2_se = SEBlock(56, reduction=4)
        self.enc3 = DSConvBlock(56, 80)
        self.enc3_se = SEBlock(80, reduction=4)
        self.pool = nn.MaxPool2d(2, 2)

        # Dilated conv for expanded receptive field
        self.dilated = DilatedDSConv(80, dilation=2)

        # Bottleneck: DSConv + Attention (no SE, no texture)
        self.bottleneck = DSConvBlock(80, 80)
        self.attn1 = LightAttentionBlock(80, heads=4)
        self.attn2 = LightAttentionBlock(80, heads=4)

        # Skip projections: adapt encoder channels to decoder channels
        self.skip3_proj = nn.Conv2d(80, 56, 1, bias=True)
        self.skip2_proj = nn.Conv2d(56, 32, 1, bias=True)

        # Decoder with SFT modulation
        # Stage 3: 80→56
        self.dec3_proj = nn.Conv2d(80, 56, 1, bias=True)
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

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Prepend Sobel channel if input is 3ch
        if x.shape[1] == 3:
            x = self.sobel_input(x)

        # Encoder
        e1 = self.enc1(x)                           # H×W×32
        e2 = self.enc2_se(self.enc2(self.pool(e1)))  # H/2×W/2×56
        e3 = self.enc3_se(self.enc3(self.pool(e2)))  # H/4×W/4×80
        e3 = self.dilated(e3)                        # RF +8px

        # Bottleneck with spatial attention
        b = self.bottleneck(self.pool(e3))           # H/8×W/8×80
        b = self.attn1(b)
        b = self.attn2(b)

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


class MangaNetV2(nn.Module):
    """
    MangaNet with SFT skip connections, texture injection, and decomposed head.

    Encoder: identical to MangaNet (3→24→48→96)
    Bottleneck: 96→128 + SE + TextureInject
    Decoder: proj conv1x1 + BN + SFT modulation + DSConvBlock (no concat)
    Head: DecomposedHead (line_mask + tone_map → grayscale)

    ~163K params (budget 200K)
    """

    def __init__(self, width: float = 1.0):
        super().__init__()
        self.width = width
        c = [int(x * width) for x in [24, 48, 96, 128]]

        # Encoder (identical to MangaNet)
        self.enc1 = DSConvBlock(3, c[0])
        self.enc2 = DSConvBlock(c[0], c[1])
        self.enc3 = DSConvBlock(c[1], c[2])
        self.pool = nn.MaxPool2d(2, 2)

        # Bottleneck + SE + Texture
        self.bottleneck = BottleneckBlock(c[2], c[3], se_reduction=4)
        self.texture = TextureInject(n_tex=8, spatial=32, out_ch=c[3])

        # Decoder with SFT modulation (no concat skip connections)
        # Stage 3: 128→96
        self.dec3_proj = nn.Conv2d(c[3], c[2], 1, bias=True)
        self.dec3_proj_bn = nn.BatchNorm2d(c[2])
        self.sft3 = SFTBlock(c[2])
        self.dec3 = DSConvBlock(c[2], c[2])

        # Stage 2: 96→48
        self.dec2_proj = nn.Conv2d(c[2], c[1], 1, bias=True)
        self.dec2_proj_bn = nn.BatchNorm2d(c[1])
        self.sft2 = SFTBlock(c[1])
        self.dec2 = DSConvBlock(c[1], c[1])

        # Stage 1: 48→24
        self.dec1_proj = nn.Conv2d(c[1], c[0], 1, bias=True)
        self.dec1_proj_bn = nn.BatchNorm2d(c[0])
        self.sft1 = SFTBlock(c[0])
        self.dec1 = DSConvBlock(c[0], c[0])

        self.up = nn.Upsample(scale_factor=2, mode="nearest")
        self.relu = nn.ReLU(inplace=True)

        # Decomposed head
        self.head = DecomposedHead(in_ch=c[0])

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Encoder
        e1 = self.enc1(x)                    # 256×256×24
        e2 = self.enc2(self.pool(e1))        # 128×128×48
        e3 = self.enc3(self.pool(e2))        # 64×64×96

        # Bottleneck + texture injection
        b = self.bottleneck(self.pool(e3))   # 32×32×128
        b = self.texture(b)                  # 32×32×128

        # Decoder with SFT modulation
        d3 = self.relu(self.dec3_proj_bn(self.dec3_proj(self.up(b))))  # 64×64×96
        d3 = self.sft3(d3, e3)                                        # modulate
        d3 = self.dec3(d3)                                             # 64×64×96

        d2 = self.relu(self.dec2_proj_bn(self.dec2_proj(self.up(d3)))) # 128×128×48
        d2 = self.sft2(d2, e2)                                        # modulate
        d2 = self.dec2(d2)                                             # 128×128×48

        d1 = self.relu(self.dec1_proj_bn(self.dec1_proj(self.up(d2)))) # 256×256×24
        d1 = self.sft1(d1, e1)                                        # modulate
        d1 = self.dec1(d1)                                             # 256×256×24

        return self.head(d1)  # (output_3ch, line_mask, tone_map)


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

    mg = MangaNet()
    print(f"MangaNet (w=1.0) params: {count_params(mg):,}")
    x256 = torch.randn(1, 3, 256, 256)
    y = mg(x256)
    print(f"MangaNet output: {y.shape}")

    mg_half = MangaNet(width=0.5)
    print(f"MangaNet (w=0.5) params: {count_params(mg_half):,}")
    y = mg_half(x256)
    print(f"MangaNet w=0.5 output: {y.shape}")

    mg2 = MangaNetV2()
    print(f"MangaNetV2 params: {count_params(mg2):,}")
    out, line, tone = mg2(x256)
    print(f"MangaNetV2 output: {out.shape}, line: {line.shape}, tone: {tone.shape}")

    mg3 = MangaNetV3()
    print(f"MangaNetV3 params: {count_params(mg3):,}")
    out, line, tone = mg3(x256)
    print(f"MangaNetV3 output: {out.shape}, line: {line.shape}, tone: {tone.shape}")

    mg4 = MangaNetV4()
    print(f"MangaNetV4 params: {count_params(mg4):,}")
    out, line, tone = mg4(x256)
    print(f"MangaNetV4 output: {out.shape}, line: {line.shape}, tone: {tone.shape}")
