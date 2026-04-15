#pragma once

#include "tensor.hpp"
#include "ops.hpp"
#include "weights.hpp"
#include "lumina/core.hpp"

#include <array>
#include <filesystem>
#include <string>
#include <utility>

namespace lumina::neural {

// ── DSConvBlock weights ─────────────────────────────────────────
//
// DSConvBlock(C_in → C_out):
//   DWConv3x3(C_in) → BN → ReLU → Conv1x1(C_in→C_out) → BN → ReLU
//   DWConv3x3(C_out) → BN → ReLU → Conv1x1(C_out→C_out) → BN
//   + Residual: Conv1x1(C_in→C_out) if C_in≠C_out, else identity
//   → ReLU

struct DSConvBlockWeights {
    DWConvWeights   dw1;     BNWeights bn1;
    Conv1x1Weights  pw1;     BNWeights bn2;
    DWConvWeights   dw2;     BNWeights bn3;
    Conv1x1Weights  pw2;     BNWeights bn4;
    Conv1x1Weights  res_proj;
    BNWeights       res_bn;
    bool has_proj;  // true if C_in != C_out
};

// ── SE block weights (bottleneck only) ──────────────────────────

struct SEWeights {
    FCWeights fc1;  // C → C/r
    FCWeights fc2;  // C/r → C
};

// ── DS-UNet-SE style model (~73K params) ────────────────────────
//
// Architecture:
//   Encoder: 3 levels (3→16→32→64) DSConvBlocks, MaxPool between
//   Bottleneck: DSConvBlock(64→96) + SE(96, r=4)
//   Decoder: 3 levels with skip connections + Upsample + reduce conv
//   Output head: Conv1x1 → Sigmoid
//
// Input:  128×128×3 (RGB float [0,1])
// Output: 128×128×out_channels (float [0,1])

class Model {
public:
    explicit Model(const std::filesystem::path& weights_path);

    Tensor forward(const Tensor& input) const;

    int out_channels() const { return m_out_channels; }
    const std::string& name() const { return m_name; }
    bool valid() const { return m_loaded; }

private:
    // DSConvBlock forward helper
    Tensor dsconv_block(const Tensor& x, const DSConvBlockWeights& w) const;
    // SE block forward helper
    Tensor se_block(const Tensor& x, const SEWeights& w) const;

    std::string m_name;
    bool m_loaded = false;
    int m_out_channels = 3;

    // Encoder
    DSConvBlockWeights m_enc1;  // 3→16
    DSConvBlockWeights m_enc2;  // 16→32
    DSConvBlockWeights m_enc3;  // 32→64

    // Bottleneck
    DSConvBlockWeights m_bottleneck;  // 64→96
    SEWeights          m_se;          // SE(96, r=4)

    // Decoder (reduce convs + dsconv blocks)
    Conv1x1Weights     m_dec3_reduce;  // 160→64
    BNWeights          m_dec3_reduce_bn;
    DSConvBlockWeights m_dec3;         // 64→64

    Conv1x1Weights     m_dec2_reduce;  // 96→32
    BNWeights          m_dec2_reduce_bn;
    DSConvBlockWeights m_dec2;         // 32→32

    Conv1x1Weights     m_dec1_reduce;  // 48→16
    BNWeights          m_dec1_reduce_bn;
    DSConvBlockWeights m_dec1;         // 16→16

    // Output head
    Conv1x1Weights m_head_conv;
};

// ── Segmenter model (~8K params) ───────────────────────────────
//
// DSConv(3→16) → DSConv(16→32) → DSConv(32→16) → Conv1x1(16→6) → Softmax
// Input:  128×128×3
// Output: 128×128×6 (style probabilities)

class Segmenter {
public:
    explicit Segmenter(const std::filesystem::path& weights_path);

    Tensor forward(const Tensor& input) const;

    bool valid() const { return m_loaded; }

private:
    bool m_loaded = false;

    DSConvBlockWeights m_conv1;  // 3→16
    DSConvBlockWeights m_conv2;  // 16→32
    DSConvBlockWeights m_conv3;  // 32→16
    Conv1x1Weights m_head;       // 16→6
};

// Softmax along channel axis (in-place friendly)
Tensor softmax_channels(const Tensor& x);

// ── CharGridNet charset (matches ascii.cpp extended ramp) ────────

constexpr int CHARGRID_N_GLYPHS = 32;

// Must match Python CHARSET = " .'`*+=~^:;,$X0O8QDZ@#%&WMBN─│/\"
// [0]     space        — empty
// [1-3]   . ' `        — EXTENDED_SPARSE
// [4-11]  * + = ~ ^ : ; , — EXTENDED_LIGHT
// [12-19] $ X 0 O 8 Q D Z — EXTENDED_MEDIUM
// [20-27] @ # % & W M B N — EXTENDED_DENSE
// [28-31] ─ │ / \      — DIRECTIONAL
constexpr std::array<char32_t, CHARGRID_N_GLYPHS> CHARGRID_CHARSET = {
    U' ', U'.', U'\'', U'`',                           // 0-3: space + SPARSE
    U'*', U'+', U'=', U'~', U'^', U':', U';', U',',   // 4-11: LIGHT
    U'$', U'X', U'0', U'O', U'8', U'Q', U'D', U'Z',   // 12-19: MEDIUM
    U'@', U'#', U'%', U'&', U'W', U'M', U'B', U'N',   // 20-27: DENSE
    U'\u2500', U'\u2502', U'/', U'\\',                  // 28-31: DIRECTIONAL
};

// ── CharGridModel (~24K params) ─────────────────────────────────
//
// Encoder-only: 3 DSConvBlocks + pool → glyph + color + orient heads
//
// Input:  WxHx3 (RGB float [0,1], any size divisible by 4)
// Output: glyph_logits W/4×H/4×N_GLYPHS, colors W/4×H/4×3, orient W/4×H/4×1

struct CharGridOutput {
    Tensor glyph_logits;  // N_GLYPHS × grid_h × grid_w
    Tensor colors;        // 3 × grid_h × grid_w
    Tensor orientation;   // 1 × grid_h × grid_w, values in [-1, 1] (= angle/pi)
};

class CharGridModel {
public:
    explicit CharGridModel(const std::filesystem::path& weights_path);

    CharGridOutput forward(const Tensor& input) const;

    // Convert grid predictions to a Scene directly
    Scene to_scene(const CharGridOutput& output,
                   int target_w, int target_h) const;

    bool valid() const { return m_loaded; }

private:
    Tensor dsconv_block(const Tensor& x, const DSConvBlockWeights& w) const;

    bool m_loaded = false;

    DSConvBlockWeights m_enc1;  // 3→32
    DSConvBlockWeights m_enc2;  // 32→64
    DSConvBlockWeights m_enc3;  // 64→64

    Conv1x1Weights m_glyph_head;   // 64→N_GLYPHS
    Conv1x1Weights m_color_head;   // 64→3
    Conv1x1Weights m_orient_head;  // 64→1
};

// ── PixelArtModel (~30K params) ──────────────────────────────
//
// Multi-scale adaptive pixel art: predicts colors at 3 resolutions
// and a detail map to choose between them.
//
// Encoder:
//   enc1: DSConvBlock(3→32),  pool → /2
//   enc2: DSConvBlock(32→64), pool → /4  → color_fine   (3, H/4, W/4)
//   enc3: DSConvBlock(64→64), pool → /8  → color_mid    (3, H/8, W/8)
//   enc4: DSConvBlock(64→64), pool → /16 → color_coarse (3, H/16, W/16)
//   detail_head at /4 scale: (1, H/4, W/4)
//
// Input:  WxHx3 (RGB float [0,1], any size divisible by 16)
// Output: colors at 3 scales + detail map

struct PixelArtOutput {
    Tensor color_fine;    // 3 × H/4 × W/4
    Tensor color_mid;     // 3 × H/8 × W/8
    Tensor color_coarse;  // 3 × H/16 × W/16
    Tensor detail;        // 1 × H/4 × W/4, values in [0, 1]
};

class PixelArtModel {
public:
    explicit PixelArtModel(const std::filesystem::path& weights_path);

    PixelArtOutput forward(const Tensor& input) const;

    // Convert multi-scale output to a Scene of Rect primitives.
    // detail > 0.66 → fine (4x4), 0.33-0.66 → mid (8x8), < 0.33 → coarse (16x16)
    Scene to_scene(const PixelArtOutput& output,
                   int target_w, int target_h) const;

    bool valid() const { return m_loaded; }

private:
    Tensor dsconv_block(const Tensor& x, const DSConvBlockWeights& w) const;

    bool m_loaded = false;

    DSConvBlockWeights m_enc1;  // 3→32
    DSConvBlockWeights m_enc2;  // 32→64
    DSConvBlockWeights m_enc3;  // 64→64
    DSConvBlockWeights m_enc4;  // 64→64

    Conv1x1Weights m_color_fine;    // 64→3
    Conv1x1Weights m_color_mid;     // 64→3
    Conv1x1Weights m_color_coarse;  // 64→3
    Conv1x1Weights m_detail_head;   // 64→1
};

// ── MangaModel (~120K params) ───────────────────────────────
//
// DSUNetSE with wider channels (24/48/96/128) for manga style.
// Resolution 256×256 for fine ink lines.
//
// Encoder: 3→24→48→96, MaxPool2d between
// Bottleneck: 96→128 + SE(r=4)
// Decoder: skip connections, 128→96→48→24
// Head: Conv1x1(24→3) + Sigmoid
//
// Input:  256×256×3 (RGB float [0,1])
// Output: 256×256×3 (float [0,1])

class MangaModel {
public:
    explicit MangaModel(const std::filesystem::path& weights_path);

    Tensor forward(const Tensor& input) const;

    bool valid() const { return m_loaded; }

private:
    Tensor dsconv_block(const Tensor& x, const DSConvBlockWeights& w) const;
    Tensor se_block(const Tensor& x, const SEWeights& w) const;

    bool m_loaded = false;

    // Encoder
    DSConvBlockWeights m_enc1;  // 3→24
    DSConvBlockWeights m_enc2;  // 24→48
    DSConvBlockWeights m_enc3;  // 48→96

    // Bottleneck
    DSConvBlockWeights m_bottleneck;  // 96→128
    SEWeights          m_se;          // SE(128, r=4)

    // Decoder
    Conv1x1Weights     m_dec3_reduce;     // 224→96
    BNWeights          m_dec3_reduce_bn;
    DSConvBlockWeights m_dec3;            // 96→96

    Conv1x1Weights     m_dec2_reduce;     // 144→48
    BNWeights          m_dec2_reduce_bn;
    DSConvBlockWeights m_dec2;            // 48→48

    Conv1x1Weights     m_dec1_reduce;     // 72→24
    BNWeights          m_dec1_reduce_bn;
    DSConvBlockWeights m_dec1;            // 24→24

    // Output head
    Conv1x1Weights m_head_conv;  // 24→3
};

// ── SFT weights (for MangaModelV2 decoder) ────────────────────

struct SFTWeights {
    Conv1x1Weights gamma_conv;  // ch→ch
    Conv1x1Weights beta_conv;   // ch→ch
};

// ── MangaModelV2 (~163K params) ───────────────────────────────
//
// MangaNet with:
//   1. SFT skip connections (encoder modulates decoder, no concat)
//   2. Texture injection in bottleneck (learnable 8×32×32 bank)
//   3. Decomposed head: line_mask + tone_map → grayscale
//
// Encoder: 3→24→48→96, MaxPool2d between
// Bottleneck: 96→128 + SE(r=4) + TextureInject(8→128)
// Decoder: proj + SFT + DSConv (×3 stages)
// Head: line conv1x1(24→1) + SoftThreshold, tone conv1x1(24→1) + Sigmoid
//       gray = (1 - line) * tone → expand to 3ch
//
// Input:  256×256×3 (RGB float [0,1])
// Output: 256×256×3 (float [0,1])

struct MangaV2Output {
    Tensor image;      // 3 × H × W (composited grayscale as RGB)
    Tensor line_mask;  // 1 × H × W
    Tensor tone_map;   // 1 × H × W
};

class MangaModelV2 {
public:
    explicit MangaModelV2(const std::filesystem::path& weights_path);

    Tensor forward(const Tensor& input) const;
    MangaV2Output forward_decomposed(const Tensor& input) const;

    bool valid() const { return m_loaded; }

private:
    Tensor dsconv_block(const Tensor& x, const DSConvBlockWeights& w) const;
    Tensor se_block(const Tensor& x, const SEWeights& w) const;
    Tensor sft_modulate(const Tensor& dec, const Tensor& enc, const SFTWeights& w) const;

    bool m_loaded = false;

    // Encoder (identical to MangaModel)
    DSConvBlockWeights m_enc1;  // 3→24
    DSConvBlockWeights m_enc2;  // 24→48
    DSConvBlockWeights m_enc3;  // 48→96

    // Bottleneck + SE + texture
    DSConvBlockWeights m_bottleneck;  // 96→128
    SEWeights          m_se;          // SE(128, r=4)
    Tensor             m_texture_embed;  // 8×32×32
    Conv1x1Weights     m_texture_proj;   // 8→128

    // Decoder: proj + SFT + DSConv (×3 stages)
    Conv1x1Weights     m_dec3_proj;      // 128→96
    BNWeights          m_dec3_proj_bn;
    SFTWeights         m_sft3;
    DSConvBlockWeights m_dec3;           // 96→96

    Conv1x1Weights     m_dec2_proj;      // 96→48
    BNWeights          m_dec2_proj_bn;
    SFTWeights         m_sft2;
    DSConvBlockWeights m_dec2;           // 48→48

    Conv1x1Weights     m_dec1_proj;      // 48→24
    BNWeights          m_dec1_proj_bn;
    SFTWeights         m_sft1;
    DSConvBlockWeights m_dec1;           // 24→24

    // Decomposed head
    Conv1x1Weights m_line_conv;   // 24→1
    Conv1x1Weights m_tone_conv;   // 24→1
    // SoftThreshold params for line activation
    float m_line_bias = 0.0f;
    float m_line_log_temp = 0.0f;
};

// ── DilatedDSConv weights ────────────────────────────────────

struct DilatedDSConvWeights {
    DWConvWeights   dw;    // dilated depthwise 3x3
    BNWeights       bn1;
    Conv1x1Weights  pw;    // pointwise 1x1
    BNWeights       bn2;
};

// ── LightAttentionBlock weights (~27K at dim=80) ─────────────
//
// Lightweight spatial self-attention with shared Q=K projection
// and DWConv+PW FFN substitute. Used in MangaModelV4 bottleneck.

struct LightAttentionWeights {
    BNWeights      norm1;
    Conv1x1Weights qk;     // shared Q=K projection
    Conv1x1Weights v;      // value projection
    Conv1x1Weights proj;   // output projection
    BNWeights      norm2;
    DWConvWeights  dw;     // FFN depthwise 3x3
    Conv1x1Weights pw;     // FFN pointwise 1x1
};

// ── MangaConfig — describes any manga model variant ─────────

struct MangaConfig {
    int in_channels = 3;
    std::array<int, 3> enc_channels = {24, 48, 96};
    int bottleneck_channels = 128;
    bool has_se_encoder = false;   // SE blocks after enc2/enc3
    bool has_dilated = false;      // DilatedDSConv after enc3
    int dilated_rate = 2;
    bool use_sft = false;          // false = concat skip, true = SFT
    bool has_texture = false;      // TextureInject in bottleneck
    bool decomposed_head = false;  // line+tone vs sigmoid
    bool sobel_input = false;      // auto Sobel on 3ch input → 4ch
    bool has_bottleneck_se = true;  // SE in bottleneck (V1-V3), false for V4
    bool has_attention = false;     // LightAttention blocks in bottleneck (V4)
    int n_attention_blocks = 0;
    int attention_heads = 4;
    bool has_skip_proj = false;     // encoder→decoder skip channel projection (V4)
};

// ── MangaModelUnified — loads any manga variant from v2 .lmw ─

class MangaModelUnified {
public:
    explicit MangaModelUnified(const std::filesystem::path& weights_path);

    Tensor forward(const Tensor& input) const;
    MangaV2Output forward_decomposed(const Tensor& input) const;

    bool valid() const { return m_loaded; }
    bool has_decomposed_head() const { return m_cfg.decomposed_head; }
    const MangaConfig& config() const { return m_cfg; }

private:
    Tensor dsconv_block(const Tensor& x, const DSConvBlockWeights& w) const;
    Tensor se_block(const Tensor& x, const SEWeights& w) const;
    Tensor sft_modulate(const Tensor& dec, const Tensor& enc, const SFTWeights& w) const;
    Tensor compute_sobel(const Tensor& rgb) const;
    Tensor attention_block(const Tensor& x, const LightAttentionWeights& w) const;

    bool m_loaded = false;
    MangaConfig m_cfg;

    // Encoder
    DSConvBlockWeights m_enc1;
    DSConvBlockWeights m_enc2;
    DSConvBlockWeights m_enc3;

    // Optional encoder SE blocks
    SEWeights m_enc2_se;
    SEWeights m_enc3_se;

    // Optional dilated conv after enc3
    DilatedDSConvWeights m_dilated;

    // Bottleneck + optional SE
    DSConvBlockWeights m_bottleneck;
    SEWeights          m_se;

    // Optional attention blocks (V4)
    std::vector<LightAttentionWeights> m_attn_blocks;

    // Optional skip projections (V4 — enc→dec channel adaptation)
    Conv1x1Weights m_skip3_proj;
    Conv1x1Weights m_skip2_proj;

    // Optional texture injection
    Tensor         m_texture_embed;   // n_tex × spatial × spatial
    Conv1x1Weights m_texture_proj;    // n_tex → bottleneck_channels

    // Decoder — concat path (V1)
    Conv1x1Weights     m_dec3_reduce;
    BNWeights          m_dec3_reduce_bn;
    Conv1x1Weights     m_dec2_reduce;
    BNWeights          m_dec2_reduce_bn;
    Conv1x1Weights     m_dec1_reduce;
    BNWeights          m_dec1_reduce_bn;

    // Decoder — SFT path (V2/V3)
    Conv1x1Weights     m_dec3_proj;
    BNWeights          m_dec3_proj_bn;
    SFTWeights         m_sft3;
    Conv1x1Weights     m_dec2_proj;
    BNWeights          m_dec2_proj_bn;
    SFTWeights         m_sft2;
    Conv1x1Weights     m_dec1_proj;
    BNWeights          m_dec1_proj_bn;
    SFTWeights         m_sft1;

    // Decoder DSConv blocks (shared by both paths)
    DSConvBlockWeights m_dec3;
    DSConvBlockWeights m_dec2;
    DSConvBlockWeights m_dec1;

    // Sigmoid head (V1)
    Conv1x1Weights m_head_conv;

    // Decomposed head (V2/V3)
    Conv1x1Weights m_line_conv;
    Conv1x1Weights m_tone_conv;
    float m_line_bias = 0.0f;
    float m_line_log_temp = 0.0f;
};

} // namespace lumina::neural
