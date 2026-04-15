"""
Export PyTorch model weights to .lmw (Lumina Model Weights) binary format.

Usage:
    python export_weights.py \
        --checkpoint models/ascii.pt \
        --model-type style \
        --output ../models/ascii.lmw

.lmw format:
    Header:  magic(4) "LMW\\0" | version(4) | n_layers(4)
    Per layer: name_len(4) | name(N) | n_dims(4) | dims[](4×n) | data(float32[])
"""

import argparse
import struct
from pathlib import Path

import torch
import numpy as np

from model import DSUNetSE, CharGridNet, PixelArtNet, MangaNet, MangaNetV2, MangaNetV3, MangaNetV4


LMW_MAGIC = 0x004D4C57   # "LMW\0" little-endian
LMW_VERSION_1 = 1
LMW_VERSION_2 = 2
LMW_VERSION = LMW_VERSION_1  # default for write_lmw()


def _dsconv_block_keys(pt_prefix: str, lmw_prefix: str, has_proj: bool) -> dict:
    """Generate key mapping for a DSConvBlock."""
    m = {
        f"{pt_prefix}.dw1.weight":  f"{lmw_prefix}.dw1.weight",
        f"{pt_prefix}.dw1.bias":    f"{lmw_prefix}.dw1.bias",
        f"{pt_prefix}.bn1.weight":  f"{lmw_prefix}.bn1.weight",
        f"{pt_prefix}.bn1.bias":    f"{lmw_prefix}.bn1.bias",
        f"{pt_prefix}.bn1.running_mean": f"{lmw_prefix}.bn1.running_mean",
        f"{pt_prefix}.bn1.running_var":  f"{lmw_prefix}.bn1.running_var",
        f"{pt_prefix}.pw1.weight":  f"{lmw_prefix}.pw1.weight",
        f"{pt_prefix}.pw1.bias":    f"{lmw_prefix}.pw1.bias",
        f"{pt_prefix}.bn2.weight":  f"{lmw_prefix}.bn2.weight",
        f"{pt_prefix}.bn2.bias":    f"{lmw_prefix}.bn2.bias",
        f"{pt_prefix}.bn2.running_mean": f"{lmw_prefix}.bn2.running_mean",
        f"{pt_prefix}.bn2.running_var":  f"{lmw_prefix}.bn2.running_var",
        f"{pt_prefix}.dw2.weight":  f"{lmw_prefix}.dw2.weight",
        f"{pt_prefix}.dw2.bias":    f"{lmw_prefix}.dw2.bias",
        f"{pt_prefix}.bn3.weight":  f"{lmw_prefix}.bn3.weight",
        f"{pt_prefix}.bn3.bias":    f"{lmw_prefix}.bn3.bias",
        f"{pt_prefix}.bn3.running_mean": f"{lmw_prefix}.bn3.running_mean",
        f"{pt_prefix}.bn3.running_var":  f"{lmw_prefix}.bn3.running_var",
        f"{pt_prefix}.pw2.weight":  f"{lmw_prefix}.pw2.weight",
        f"{pt_prefix}.pw2.bias":    f"{lmw_prefix}.pw2.bias",
        f"{pt_prefix}.bn4.weight":  f"{lmw_prefix}.bn4.weight",
        f"{pt_prefix}.bn4.bias":    f"{lmw_prefix}.bn4.bias",
        f"{pt_prefix}.bn4.running_mean": f"{lmw_prefix}.bn4.running_mean",
        f"{pt_prefix}.bn4.running_var":  f"{lmw_prefix}.bn4.running_var",
    }
    if has_proj:
        m.update({
            f"{pt_prefix}.res_proj.weight": f"{lmw_prefix}.res_proj.weight",
            f"{pt_prefix}.res_proj.bias":   f"{lmw_prefix}.res_proj.bias",
            f"{pt_prefix}.res_bn.weight":   f"{lmw_prefix}.res_bn.weight",
            f"{pt_prefix}.res_bn.bias":     f"{lmw_prefix}.res_bn.bias",
            f"{pt_prefix}.res_bn.running_mean": f"{lmw_prefix}.res_bn.running_mean",
            f"{pt_prefix}.res_bn.running_var":  f"{lmw_prefix}.res_bn.running_var",
        })
    return m


def _build_style_key_map() -> dict:
    m = {}
    # Encoder blocks (all have projection)
    m.update(_dsconv_block_keys("enc1", "enc1", has_proj=True))
    m.update(_dsconv_block_keys("enc2", "enc2", has_proj=True))
    m.update(_dsconv_block_keys("enc3", "enc3", has_proj=True))
    # Bottleneck (DSConvBlock + SE)
    m.update(_dsconv_block_keys("bottleneck.block", "bottleneck", has_proj=True))
    # SE block
    m.update({
        "bottleneck.se.fc1.weight": "se.fc1.weight",
        "bottleneck.se.fc1.bias":   "se.fc1.bias",
        "bottleneck.se.fc2.weight": "se.fc2.weight",
        "bottleneck.se.fc2.bias":   "se.fc2.bias",
    })
    # Decoder reduce convs + DSConvBlocks (no projection, C_in == C_out)
    m.update({
        "dec3_reduce.weight":             "dec3.reduce.weight",
        "dec3_reduce.bias":               "dec3.reduce.bias",
        "dec3_reduce_bn.weight":          "dec3.reduce_bn.weight",
        "dec3_reduce_bn.bias":            "dec3.reduce_bn.bias",
        "dec3_reduce_bn.running_mean":    "dec3.reduce_bn.running_mean",
        "dec3_reduce_bn.running_var":     "dec3.reduce_bn.running_var",
    })
    m.update(_dsconv_block_keys("dec3", "dec3", has_proj=False))
    m.update({
        "dec2_reduce.weight":             "dec2.reduce.weight",
        "dec2_reduce.bias":               "dec2.reduce.bias",
        "dec2_reduce_bn.weight":          "dec2.reduce_bn.weight",
        "dec2_reduce_bn.bias":            "dec2.reduce_bn.bias",
        "dec2_reduce_bn.running_mean":    "dec2.reduce_bn.running_mean",
        "dec2_reduce_bn.running_var":     "dec2.reduce_bn.running_var",
    })
    m.update(_dsconv_block_keys("dec2", "dec2", has_proj=False))
    m.update({
        "dec1_reduce.weight":             "dec1.reduce.weight",
        "dec1_reduce.bias":               "dec1.reduce.bias",
        "dec1_reduce_bn.weight":          "dec1.reduce_bn.weight",
        "dec1_reduce_bn.bias":            "dec1.reduce_bn.bias",
        "dec1_reduce_bn.running_mean":    "dec1.reduce_bn.running_mean",
        "dec1_reduce_bn.running_var":     "dec1.reduce_bn.running_var",
    })
    m.update(_dsconv_block_keys("dec1", "dec1", has_proj=False))
    # Output head
    m.update({
        "head.0.weight": "head.conv.weight",
        "head.0.bias":   "head.conv.bias",
    })
    return m


def _build_segmenter_key_map() -> dict:
    m = {}
    m.update(_dsconv_block_keys("conv1", "conv1", has_proj=True))
    m.update(_dsconv_block_keys("conv2", "conv2", has_proj=True))
    m.update(_dsconv_block_keys("conv3", "conv3", has_proj=True))
    m.update({
        "head.weight": "head.weight",
        "head.bias":   "head.bias",
    })
    return m


def _build_chargrid_key_map() -> dict:
    m = {}
    # Encoder blocks
    m.update(_dsconv_block_keys("enc1", "enc1", has_proj=True))   # 3→32
    m.update(_dsconv_block_keys("enc2", "enc2", has_proj=True))   # 32→64
    m.update(_dsconv_block_keys("enc3", "enc3", has_proj=False))  # 64→64
    # Glyph head
    m.update({
        "glyph_head.weight": "glyph_head.weight",
        "glyph_head.bias":   "glyph_head.bias",
    })
    # Color head
    m.update({
        "color_head.0.weight": "color_head.weight",
        "color_head.0.bias":   "color_head.bias",
    })
    # Orientation head
    m.update({
        "orient_head.0.weight": "orient_head.weight",
        "orient_head.0.bias":   "orient_head.bias",
    })
    return m


def _build_pixelart_key_map() -> dict:
    m = {}
    # Encoder blocks
    m.update(_dsconv_block_keys("enc1", "enc1", has_proj=True))   # 3→32
    m.update(_dsconv_block_keys("enc2", "enc2", has_proj=True))   # 32→64
    m.update(_dsconv_block_keys("enc3", "enc3", has_proj=False))  # 64→64
    m.update(_dsconv_block_keys("enc4", "enc4", has_proj=False))  # 64→64
    # Color heads (nn.Sequential: index 0 is Conv2d)
    m.update({
        "color_fine.0.weight": "color_fine.weight",
        "color_fine.0.bias":   "color_fine.bias",
        "color_mid.0.weight":  "color_mid.weight",
        "color_mid.0.bias":    "color_mid.bias",
        "color_coarse.0.weight": "color_coarse.weight",
        "color_coarse.0.bias":   "color_coarse.bias",
    })
    # Detail head
    m.update({
        "detail_head.0.weight": "detail_head.weight",
        "detail_head.0.bias":   "detail_head.bias",
    })
    return m


STYLE_KEY_MAP = _build_style_key_map()
SEGMENTER_KEY_MAP = _build_segmenter_key_map()
CHARGRID_KEY_MAP = _build_chargrid_key_map()
def _build_manga_key_map() -> dict:
    """MangaNet key map — DSUNetSE with channels 24/48/96/128."""
    m = {}
    # Encoder blocks (all have projection)
    m.update(_dsconv_block_keys("enc1", "enc1", has_proj=True))    # 3→24
    m.update(_dsconv_block_keys("enc2", "enc2", has_proj=True))    # 24→48
    m.update(_dsconv_block_keys("enc3", "enc3", has_proj=True))    # 48→96
    # Bottleneck (DSConvBlock + SE)
    m.update(_dsconv_block_keys("bottleneck.block", "bottleneck", has_proj=True))  # 96→128
    # SE block
    m.update({
        "bottleneck.se.fc1.weight": "se.fc1.weight",
        "bottleneck.se.fc1.bias":   "se.fc1.bias",
        "bottleneck.se.fc2.weight": "se.fc2.weight",
        "bottleneck.se.fc2.bias":   "se.fc2.bias",
    })
    # Decoder reduce convs + DSConvBlocks
    m.update({
        "dec3_reduce.weight":             "dec3.reduce.weight",
        "dec3_reduce.bias":               "dec3.reduce.bias",
        "dec3_reduce_bn.weight":          "dec3.reduce_bn.weight",
        "dec3_reduce_bn.bias":            "dec3.reduce_bn.bias",
        "dec3_reduce_bn.running_mean":    "dec3.reduce_bn.running_mean",
        "dec3_reduce_bn.running_var":     "dec3.reduce_bn.running_var",
    })
    m.update(_dsconv_block_keys("dec3", "dec3", has_proj=False))   # 96→96
    m.update({
        "dec2_reduce.weight":             "dec2.reduce.weight",
        "dec2_reduce.bias":               "dec2.reduce.bias",
        "dec2_reduce_bn.weight":          "dec2.reduce_bn.weight",
        "dec2_reduce_bn.bias":            "dec2.reduce_bn.bias",
        "dec2_reduce_bn.running_mean":    "dec2.reduce_bn.running_mean",
        "dec2_reduce_bn.running_var":     "dec2.reduce_bn.running_var",
    })
    m.update(_dsconv_block_keys("dec2", "dec2", has_proj=False))   # 48→48
    m.update({
        "dec1_reduce.weight":             "dec1.reduce.weight",
        "dec1_reduce.bias":               "dec1.reduce.bias",
        "dec1_reduce_bn.weight":          "dec1.reduce_bn.weight",
        "dec1_reduce_bn.bias":            "dec1.reduce_bn.bias",
        "dec1_reduce_bn.running_mean":    "dec1.reduce_bn.running_mean",
        "dec1_reduce_bn.running_var":     "dec1.reduce_bn.running_var",
    })
    m.update(_dsconv_block_keys("dec1", "dec1", has_proj=False))   # 24→24
    # Output head
    m.update({
        "head.0.weight": "head.conv.weight",
        "head.0.bias":   "head.conv.bias",
    })
    return m


PIXELART_KEY_MAP = _build_pixelart_key_map()
MANGA_KEY_MAP = _build_manga_key_map()


def _sft_keys(pt_prefix: str, lmw_prefix: str) -> dict:
    """Generate key mapping for an SFTBlock."""
    return {
        f"{pt_prefix}.gamma_conv.weight": f"{lmw_prefix}.gamma_conv.weight",
        f"{pt_prefix}.gamma_conv.bias":   f"{lmw_prefix}.gamma_conv.bias",
        f"{pt_prefix}.beta_conv.weight":  f"{lmw_prefix}.beta_conv.weight",
        f"{pt_prefix}.beta_conv.bias":    f"{lmw_prefix}.beta_conv.bias",
    }


def _build_manga_v2_key_map() -> dict:
    """MangaNetV2 key map — SFT decoder + texture inject + decomposed head."""
    m = {}
    # Encoder (identical to MangaNet)
    m.update(_dsconv_block_keys("enc1", "enc1", has_proj=True))    # 3→24
    m.update(_dsconv_block_keys("enc2", "enc2", has_proj=True))    # 24→48
    m.update(_dsconv_block_keys("enc3", "enc3", has_proj=True))    # 48→96

    # Bottleneck + SE
    m.update(_dsconv_block_keys("bottleneck.block", "bottleneck", has_proj=True))  # 96→128
    m.update({
        "bottleneck.se.fc1.weight": "se.fc1.weight",
        "bottleneck.se.fc1.bias":   "se.fc1.bias",
        "bottleneck.se.fc2.weight": "se.fc2.weight",
        "bottleneck.se.fc2.bias":   "se.fc2.bias",
    })

    # Texture injection
    m.update({
        "texture.embed":          "texture.embed",
        "texture.proj.weight":    "texture.proj.weight",
        "texture.proj.bias":      "texture.proj.bias",
    })

    # Decoder stage 3: proj + SFT + DSConv
    m.update({
        "dec3_proj.weight":             "dec3.proj.weight",
        "dec3_proj.bias":               "dec3.proj.bias",
        "dec3_proj_bn.weight":          "dec3.proj_bn.weight",
        "dec3_proj_bn.bias":            "dec3.proj_bn.bias",
        "dec3_proj_bn.running_mean":    "dec3.proj_bn.running_mean",
        "dec3_proj_bn.running_var":     "dec3.proj_bn.running_var",
    })
    m.update(_sft_keys("sft3", "sft3"))
    m.update(_dsconv_block_keys("dec3", "dec3", has_proj=False))

    # Decoder stage 2
    m.update({
        "dec2_proj.weight":             "dec2.proj.weight",
        "dec2_proj.bias":               "dec2.proj.bias",
        "dec2_proj_bn.weight":          "dec2.proj_bn.weight",
        "dec2_proj_bn.bias":            "dec2.proj_bn.bias",
        "dec2_proj_bn.running_mean":    "dec2.proj_bn.running_mean",
        "dec2_proj_bn.running_var":     "dec2.proj_bn.running_var",
    })
    m.update(_sft_keys("sft2", "sft2"))
    m.update(_dsconv_block_keys("dec2", "dec2", has_proj=False))

    # Decoder stage 1
    m.update({
        "dec1_proj.weight":             "dec1.proj.weight",
        "dec1_proj.bias":               "dec1.proj.bias",
        "dec1_proj_bn.weight":          "dec1.proj_bn.weight",
        "dec1_proj_bn.bias":            "dec1.proj_bn.bias",
        "dec1_proj_bn.running_mean":    "dec1.proj_bn.running_mean",
        "dec1_proj_bn.running_var":     "dec1.proj_bn.running_var",
    })
    m.update(_sft_keys("sft1", "sft1"))
    m.update(_dsconv_block_keys("dec1", "dec1", has_proj=False))

    # Decomposed head
    m.update({
        "head.line_conv.weight":     "head.line_conv.weight",
        "head.line_conv.bias":       "head.line_conv.bias",
        "head.tone_conv.weight":     "head.tone_conv.weight",
        "head.tone_conv.bias":       "head.tone_conv.bias",
        "head.line_act.bias":        "head.line_act.bias",
        "head.line_act.log_temp":    "head.line_act.log_temp",
    })

    return m


MANGA_V2_KEY_MAP = _build_manga_v2_key_map()


def _se_keys(pt_prefix: str, lmw_prefix: str) -> dict:
    """Generate key mapping for an SEBlock."""
    return {
        f"{pt_prefix}.fc1.weight": f"{lmw_prefix}.fc1.weight",
        f"{pt_prefix}.fc1.bias":   f"{lmw_prefix}.fc1.bias",
        f"{pt_prefix}.fc2.weight": f"{lmw_prefix}.fc2.weight",
        f"{pt_prefix}.fc2.bias":   f"{lmw_prefix}.fc2.bias",
    }


def _dilated_dsconv_keys(pt_prefix: str, lmw_prefix: str) -> dict:
    """Generate key mapping for a DilatedDSConv block."""
    return {
        f"{pt_prefix}.dw.weight":  f"{lmw_prefix}.dw.weight",
        f"{pt_prefix}.dw.bias":    f"{lmw_prefix}.dw.bias",
        f"{pt_prefix}.bn1.weight": f"{lmw_prefix}.bn1.weight",
        f"{pt_prefix}.bn1.bias":   f"{lmw_prefix}.bn1.bias",
        f"{pt_prefix}.bn1.running_mean": f"{lmw_prefix}.bn1.running_mean",
        f"{pt_prefix}.bn1.running_var":  f"{lmw_prefix}.bn1.running_var",
        f"{pt_prefix}.pw.weight":  f"{lmw_prefix}.pw.weight",
        f"{pt_prefix}.pw.bias":    f"{lmw_prefix}.pw.bias",
        f"{pt_prefix}.bn2.weight": f"{lmw_prefix}.bn2.weight",
        f"{pt_prefix}.bn2.bias":   f"{lmw_prefix}.bn2.bias",
        f"{pt_prefix}.bn2.running_mean": f"{lmw_prefix}.bn2.running_mean",
        f"{pt_prefix}.bn2.running_var":  f"{lmw_prefix}.bn2.running_var",
    }


def _build_manga_v3_key_map() -> dict:
    """MangaNetV3 key map — wider + dilated + SE encoder + Sobel input."""
    m = {}
    # Encoder (4ch input, wider channels)
    m.update(_dsconv_block_keys("enc1", "enc1", has_proj=True))    # 4→32
    m.update(_dsconv_block_keys("enc2", "enc2", has_proj=True))    # 32→64
    m.update(_se_keys("enc2_se", "enc2_se"))
    m.update(_dsconv_block_keys("enc3", "enc3", has_proj=True))    # 64→96
    m.update(_se_keys("enc3_se", "enc3_se"))

    # Dilated conv
    m.update(_dilated_dsconv_keys("dilated", "dilated"))

    # Bottleneck + SE
    m.update(_dsconv_block_keys("bottleneck.block", "bottleneck", has_proj=True))  # 96→128
    m.update(_se_keys("bottleneck.se", "se"))

    # Texture injection
    m.update({
        "texture.embed":          "texture.embed",
        "texture.proj.weight":    "texture.proj.weight",
        "texture.proj.bias":      "texture.proj.bias",
    })

    # Decoder stages (same pattern as V2)
    for i, stage in [(3, "dec3"), (2, "dec2"), (1, "dec1")]:
        m.update({
            f"{stage}_proj.weight":          f"{stage}.proj.weight",
            f"{stage}_proj.bias":            f"{stage}.proj.bias",
            f"{stage}_proj_bn.weight":       f"{stage}.proj_bn.weight",
            f"{stage}_proj_bn.bias":         f"{stage}.proj_bn.bias",
            f"{stage}_proj_bn.running_mean": f"{stage}.proj_bn.running_mean",
            f"{stage}_proj_bn.running_var":  f"{stage}.proj_bn.running_var",
        })
        m.update(_sft_keys(f"sft{i}", f"sft{i}"))
        m.update(_dsconv_block_keys(stage, stage, has_proj=False))

    # Decomposed head
    m.update({
        "head.line_conv.weight":     "head.line_conv.weight",
        "head.line_conv.bias":       "head.line_conv.bias",
        "head.tone_conv.weight":     "head.tone_conv.weight",
        "head.tone_conv.bias":       "head.tone_conv.bias",
        "head.line_act.bias":        "head.line_act.bias",
        "head.line_act.log_temp":    "head.line_act.log_temp",
    })

    return m


MANGA_V3_KEY_MAP = _build_manga_v3_key_map()


def detect_manga_meta(model: torch.nn.Module) -> dict[str, str]:
    """Auto-detect metadata from a MangaNet/V2/V3/V4 model structure."""
    meta = {"model_family": "manga"}

    # Sobel input → 4ch
    has_sobel = hasattr(model, 'sobel_input') and callable(model.sobel_input)
    meta["sobel_input"] = "1" if has_sobel else "0"
    meta["in_channels"] = "4" if has_sobel else "3"

    # Encoder SE blocks
    meta["has_se_encoder"] = "1" if hasattr(model, "enc2_se") else "0"

    # Dilated conv
    meta["has_dilated"] = "1" if hasattr(model, "dilated") else "0"
    if hasattr(model, "dilated") and hasattr(model.dilated, "dw"):
        dilation = model.dilated.dw.dilation
        meta["dilated_rate"] = str(dilation[0] if isinstance(dilation, tuple) else dilation)
    else:
        meta["dilated_rate"] = "2"

    # Decoder type: SFT vs concat
    meta["decoder_type"] = "sft" if hasattr(model, "sft1") else "concat"

    # Texture injection
    meta["has_texture"] = "1" if hasattr(model, "texture") else "0"

    # Head type
    has_decomposed = hasattr(model, "head") and hasattr(model.head, "line_conv")
    meta["head_type"] = "decomposed" if has_decomposed else "sigmoid"

    # Encoder channel sizes from weights
    enc1_out = model.enc1.pw1.weight.shape[0]
    enc2_out = model.enc2.pw1.weight.shape[0]
    enc3_out = model.enc3.pw1.weight.shape[0]
    meta["encoder_channels"] = f"{enc1_out},{enc2_out},{enc3_out}"

    # Bottleneck — V4 has DSConvBlock directly, V1-V3 have BottleneckBlock wrapper
    has_attn = hasattr(model, "attn1")
    if has_attn:
        # V4: bottleneck is a plain DSConvBlock
        bn_out = model.bottleneck.pw1.weight.shape[0]
        meta["bottleneck_type"] = "attention"
        # Count attention blocks
        n_blocks = 0
        i = 1
        while hasattr(model, f"attn{i}"):
            n_blocks += 1
            i += 1
        meta["n_attention_blocks"] = str(n_blocks)
        meta["attention_heads"] = str(model.attn1.heads)
    else:
        # V1/V2/V3: BottleneckBlock with .block submodule
        bn_out = model.bottleneck.block.pw1.weight.shape[0]
        meta["bottleneck_type"] = "se"
        meta["n_attention_blocks"] = "0"
    meta["bottleneck_channels"] = str(bn_out)

    # Skip projections (V4)
    meta["has_skip_proj"] = "1" if hasattr(model, "skip3_proj") else "0"

    return meta


def write_lmw_v2(model: torch.nn.Module, output_path: str, meta: dict[str, str]):
    """Write PyTorch model to .lmw v2 format with metadata.

    All state_dict tensors are written directly with PyTorch names (no key remapping).
    """
    state = model.state_dict()
    layers = []
    for name, tensor in state.items():
        # Skip num_batches_tracked from BatchNorm
        if "num_batches_tracked" in name:
            continue
        arr = tensor.cpu().numpy().astype(np.float32)
        layers.append((name, arr))

    with open(output_path, "wb") as f:
        # Header
        f.write(struct.pack("<I", LMW_MAGIC))
        f.write(struct.pack("<I", LMW_VERSION_2))

        # Metadata
        f.write(struct.pack("<I", len(meta)))
        for key, val in meta.items():
            key_bytes = key.encode("utf-8")
            val_bytes = val.encode("utf-8")
            f.write(struct.pack("<I", len(key_bytes)))
            f.write(key_bytes)
            f.write(struct.pack("<I", len(val_bytes)))
            f.write(val_bytes)

        # Layers
        f.write(struct.pack("<I", len(layers)))
        for name, tensor in layers:
            name_bytes = name.encode("utf-8")
            f.write(struct.pack("<I", len(name_bytes)))
            f.write(name_bytes)

            shape = tensor.shape
            f.write(struct.pack("<I", len(shape)))
            for d in shape:
                f.write(struct.pack("<I", d))

            f.write(tensor.tobytes())

    total_params = sum(t.size for _, t in layers)
    total_bytes = Path(output_path).stat().st_size
    print(f"Exported v2: {len(layers)} layers, {total_params:,} parameters, "
          f"{len(meta)} metadata entries, {total_bytes:,} bytes → {output_path}")
    for k, v in meta.items():
        print(f"  {k}: {v}")


def write_lmw(state_dict: dict, key_map: dict, output_path: str):
    """Write a PyTorch state_dict to .lmw binary format."""
    # Filter and remap keys
    layers = []
    for pt_key, lmw_name in key_map.items():
        if pt_key not in state_dict:
            print(f"  Warning: key '{pt_key}' not found in checkpoint, skipping")
            continue
        tensor = state_dict[pt_key].cpu().numpy().astype(np.float32)
        layers.append((lmw_name, tensor))

    with open(output_path, "wb") as f:
        # Header
        f.write(struct.pack("<I", LMW_MAGIC))
        f.write(struct.pack("<I", LMW_VERSION))
        f.write(struct.pack("<I", len(layers)))

        for name, tensor in layers:
            name_bytes = name.encode("utf-8")
            f.write(struct.pack("<I", len(name_bytes)))
            f.write(name_bytes)

            shape = tensor.shape
            f.write(struct.pack("<I", len(shape)))
            for d in shape:
                f.write(struct.pack("<I", d))

            f.write(tensor.tobytes())

    total_params = sum(t.size for _, t in layers)
    total_bytes = Path(output_path).stat().st_size
    print(f"Exported {len(layers)} layers, {total_params:,} parameters, "
          f"{total_bytes:,} bytes → {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Export PyTorch weights to .lmw")
    parser.add_argument("--checkpoint", required=True, help="Path to .pt checkpoint")
    parser.add_argument("--model-type", choices=["style", "segmenter", "chargrid", "pixelart", "manga", "manga-v2", "manga-v3", "manga-v4"], default="style")
    parser.add_argument("--format", choices=["v1", "v2"], default="v1",
                        help="LMW format version (v2 = self-describing with metadata)")
    parser.add_argument("--out-channels", type=int, default=3,
                        help="Output channels for style model (default: 3)")
    parser.add_argument("--output", required=True, help="Output .lmw file path")
    args = parser.parse_args()

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)

    # Load checkpoint
    state_dict = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    print(f"Loaded checkpoint: {args.checkpoint}")
    print(f"Keys: {len(state_dict)}")

    if args.format == "v2":
        # v2: instantiate model, load weights, auto-detect metadata, export all
        if args.model_type == "manga-v4":
            model = MangaNetV4()
        elif args.model_type == "manga-v3":
            model = MangaNetV3()
        elif args.model_type == "manga-v2":
            model = MangaNetV2()
        elif args.model_type == "manga":
            model = MangaNet()
        else:
            print(f"Error: --format v2 currently only supports manga model types")
            return
        model.load_state_dict(state_dict)
        model.eval()
        meta = detect_manga_meta(model)
        write_lmw_v2(model, args.output, meta)
    else:
        # v1: classic key-map export
        if args.model_type == "segmenter":
            key_map = SEGMENTER_KEY_MAP
        elif args.model_type == "chargrid":
            key_map = CHARGRID_KEY_MAP
        elif args.model_type == "pixelart":
            key_map = PIXELART_KEY_MAP
        elif args.model_type == "manga-v3":
            key_map = MANGA_V3_KEY_MAP
        elif args.model_type == "manga-v2":
            key_map = MANGA_V2_KEY_MAP
        elif args.model_type == "manga":
            key_map = MANGA_KEY_MAP
        else:
            key_map = STYLE_KEY_MAP

        write_lmw(state_dict, key_map, args.output)


if __name__ == "__main__":
    main()
