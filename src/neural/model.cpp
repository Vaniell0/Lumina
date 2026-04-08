#include "lumina/neural/model.hpp"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <stdexcept>

namespace lumina::neural {

// ── WeightTensor ────────────────────────────────────────────────

uint32_t WeightTensor::numel() const {
    uint32_t n = 1;
    for (auto d : shape) n *= d;
    return n;
}

// ── WeightFile loading ──────────────────────────────────────────

WeightFile WeightFile::load(const std::filesystem::path& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot open weights: " + path.string());

    auto read_u32 = [&]() -> uint32_t {
        uint32_t v;
        f.read(reinterpret_cast<char*>(&v), 4);
        return v;
    };

    // Header
    uint32_t magic = read_u32();
    if (magic != LMW_MAGIC)
        throw std::runtime_error("Invalid .lmw magic in " + path.string());

    uint32_t version = read_u32();
    if (version != LMW_VERSION)
        throw std::runtime_error("Unsupported .lmw version: " + std::to_string(version));

    uint32_t n_layers = read_u32();

    WeightFile wf;
    for (uint32_t i = 0; i < n_layers; ++i) {
        WeightTensor wt;

        uint32_t name_len = read_u32();
        wt.name.resize(name_len);
        f.read(wt.name.data(), name_len);

        uint32_t n_dims = read_u32();
        wt.shape.resize(n_dims);
        f.read(reinterpret_cast<char*>(wt.shape.data()), n_dims * 4);

        uint32_t n = wt.numel();
        wt.data.resize(n);
        f.read(reinterpret_cast<char*>(wt.data.data()), n * sizeof(float));

        wf.tensors[wt.name] = std::move(wt);
    }

    return wf;
}

ConvWeights WeightFile::get_conv(const std::string& prefix) const {
    const auto& wt = tensors.at(prefix + ".weight");
    const auto& bt = tensors.at(prefix + ".bias");

    ConvWeights cw;
    cw.out_channels = static_cast<int>(wt.shape[0]);
    cw.in_channels  = static_cast<int>(wt.shape[1]);
    cw.kernel = wt.data;
    cw.bias   = bt.data;
    return cw;
}

Conv1x1Weights WeightFile::get_conv1x1(const std::string& prefix) const {
    const auto& wt = tensors.at(prefix + ".weight");
    const auto& bt = tensors.at(prefix + ".bias");

    Conv1x1Weights cw;
    cw.out_channels = static_cast<int>(wt.shape[0]);
    cw.in_channels  = static_cast<int>(wt.shape[1]);
    cw.kernel = wt.data;
    cw.bias   = bt.data;
    return cw;
}

DWConvWeights WeightFile::get_dwconv(const std::string& prefix) const {
    const auto& wt = tensors.at(prefix + ".weight");
    const auto& bt = tensors.at(prefix + ".bias");

    DWConvWeights dw;
    dw.channels = static_cast<int>(wt.shape[0]);
    dw.kernel = wt.data;
    dw.bias   = bt.data;
    return dw;
}

FCWeights WeightFile::get_fc(const std::string& prefix) const {
    const auto& wt = tensors.at(prefix + ".weight");
    const auto& bt = tensors.at(prefix + ".bias");

    FCWeights fc;
    fc.out_features = static_cast<int>(wt.shape[0]);
    fc.in_features  = static_cast<int>(wt.shape[1]);
    fc.weight = wt.data;
    fc.bias   = bt.data;
    return fc;
}

BNWeights WeightFile::get_bn(const std::string& prefix) const {
    BNWeights bn;
    const auto& g = tensors.at(prefix + ".weight");
    bn.channels = static_cast<int>(g.shape[0]);
    bn.gamma = g.data;
    bn.beta  = tensors.at(prefix + ".bias").data;
    bn.mean  = tensors.at(prefix + ".running_mean").data;
    bn.var   = tensors.at(prefix + ".running_var").data;
    return bn;
}

// ── DSConvBlock weight loading helper ──────────────────────────

static DSConvBlockWeights load_dsconv_block(const WeightFile& wf,
                                             const std::string& prefix,
                                             bool has_proj) {
    DSConvBlockWeights b;
    b.has_proj = has_proj;
    b.dw1 = wf.get_dwconv(prefix + ".dw1");
    b.bn1 = wf.get_bn(prefix + ".bn1");
    b.pw1 = wf.get_conv1x1(prefix + ".pw1");
    b.bn2 = wf.get_bn(prefix + ".bn2");
    b.dw2 = wf.get_dwconv(prefix + ".dw2");
    b.bn3 = wf.get_bn(prefix + ".bn3");
    b.pw2 = wf.get_conv1x1(prefix + ".pw2");
    b.bn4 = wf.get_bn(prefix + ".bn4");
    if (has_proj) {
        b.res_proj = wf.get_conv1x1(prefix + ".res_proj");
        b.res_bn   = wf.get_bn(prefix + ".res_bn");
    }
    return b;
}

// ── Model helpers ─────────────────────────────────────────────

Tensor Model::dsconv_block(const Tensor& x, const DSConvBlockWeights& w) const {
    // First depthwise separable: DW3x3 → BN → ReLU → PW1x1 → BN → ReLU
    auto out = relu(batch_norm(depthwise_conv3x3(x, w.dw1), w.bn1));
    out = relu(batch_norm(conv1x1(out, w.pw1), w.bn2));

    // Second depthwise separable: DW3x3 → BN → ReLU → PW1x1 → BN
    out = relu(batch_norm(depthwise_conv3x3(out, w.dw2), w.bn3));
    out = batch_norm(conv1x1(out, w.pw2), w.bn4);

    // Residual
    if (w.has_proj) {
        auto res = batch_norm(conv1x1(x, w.res_proj), w.res_bn);
        out = relu(add(out, res));
    } else {
        out = relu(add(out, x));
    }
    return out;
}

Tensor Model::se_block(const Tensor& x, const SEWeights& w) const {
    // Global average pool → FC → ReLU → FC → Sigmoid → Scale
    auto s = global_avg_pool(x);
    s = relu(fc(s, w.fc1));
    s = sigmoid(fc(s, w.fc2));

    // Scale: multiply each channel of x by corresponding s value
    Tensor out(x.c, x.h, x.w);
    int hw = x.h * x.w;
    for (int ch = 0; ch < x.c; ++ch) {
        float scale = s.data[ch];
        const float* src = x.channel_ptr(ch);
        float* dst = out.channel_ptr(ch);
        for (int i = 0; i < hw; ++i) {
            dst[i] = src[i] * scale;
        }
    }
    return out;
}

// ── Model ───────────────────────────────────────────────────────

Model::Model(const std::filesystem::path& weights_path) {
    m_name = weights_path.stem().string();

    try {
        auto wf = WeightFile::load(weights_path);

        // Encoder blocks (all have projection since C_in != C_out)
        m_enc1 = load_dsconv_block(wf, "enc1", true);  // 3→16
        m_enc2 = load_dsconv_block(wf, "enc2", true);  // 16→32
        m_enc3 = load_dsconv_block(wf, "enc3", true);  // 32→64

        // Bottleneck + SE
        m_bottleneck = load_dsconv_block(wf, "bottleneck", true);  // 64→96
        m_se.fc1 = wf.get_fc("se.fc1");
        m_se.fc2 = wf.get_fc("se.fc2");

        // Decoder reduce convs + blocks
        m_dec3_reduce    = wf.get_conv1x1("dec3.reduce");
        m_dec3_reduce_bn = wf.get_bn("dec3.reduce_bn");
        m_dec3 = load_dsconv_block(wf, "dec3", false);  // 64→64

        m_dec2_reduce    = wf.get_conv1x1("dec2.reduce");
        m_dec2_reduce_bn = wf.get_bn("dec2.reduce_bn");
        m_dec2 = load_dsconv_block(wf, "dec2", false);  // 32→32

        m_dec1_reduce    = wf.get_conv1x1("dec1.reduce");
        m_dec1_reduce_bn = wf.get_bn("dec1.reduce_bn");
        m_dec1 = load_dsconv_block(wf, "dec1", false);  // 16→16

        // Output head
        m_head_conv = wf.get_conv1x1("head.conv");
        m_out_channels = m_head_conv.out_channels;

        m_loaded = true;
        spdlog::info("Loaded model '{}': {} output channels", m_name, m_out_channels);
    } catch (const std::exception& e) {
        spdlog::error("Failed to load model '{}': {}", m_name, e.what());
        m_loaded = false;
    }
}

Tensor Model::forward(const Tensor& input) const {
    assert(m_loaded);
    assert(input.c == 3);

    // Encoder
    auto e1 = dsconv_block(input, m_enc1);   // 128×128×16
    auto p1 = max_pool2x2(e1);               // 64×64×16

    auto e2 = dsconv_block(p1, m_enc2);      // 64×64×32
    auto p2 = max_pool2x2(e2);               // 32×32×32

    auto e3 = dsconv_block(p2, m_enc3);      // 32×32×64
    auto p3 = max_pool2x2(e3);               // 16×16×64

    // Bottleneck + SE
    auto bn = dsconv_block(p3, m_bottleneck);  // 16×16×96
    bn = se_block(bn, m_se);                   // 16×16×96

    // Decoder with skip connections
    auto u3 = concat_channels(upsample2x(bn), e3);              // 32×32×(96+64)=160
    auto d3 = relu(batch_norm(conv1x1(u3, m_dec3_reduce), m_dec3_reduce_bn));  // 32×32×64
    d3 = dsconv_block(d3, m_dec3);                               // 32×32×64

    auto u2 = concat_channels(upsample2x(d3), e2);              // 64×64×(64+32)=96
    auto d2 = relu(batch_norm(conv1x1(u2, m_dec2_reduce), m_dec2_reduce_bn));  // 64×64×32
    d2 = dsconv_block(d2, m_dec2);                               // 64×64×32

    auto u1 = concat_channels(upsample2x(d2), e1);              // 128×128×(32+16)=48
    auto d1 = relu(batch_norm(conv1x1(u1, m_dec1_reduce), m_dec1_reduce_bn));  // 128×128×16
    d1 = dsconv_block(d1, m_dec1);                               // 128×128×16

    // Output head
    return sigmoid(conv1x1(d1, m_head_conv));  // 128×128×out_channels
}

// ── Segmenter ──────────────────────────────────────────────────

// Segmenter reuses the same dsconv_block logic but needs a free function
// since it's a different class.
static Tensor seg_dsconv_block(const Tensor& x, const DSConvBlockWeights& w) {
    auto out = relu(batch_norm(depthwise_conv3x3(x, w.dw1), w.bn1));
    out = relu(batch_norm(conv1x1(out, w.pw1), w.bn2));
    out = relu(batch_norm(depthwise_conv3x3(out, w.dw2), w.bn3));
    out = batch_norm(conv1x1(out, w.pw2), w.bn4);

    if (w.has_proj) {
        auto res = batch_norm(conv1x1(x, w.res_proj), w.res_bn);
        out = relu(add(out, res));
    } else {
        out = relu(add(out, x));
    }
    return out;
}

Segmenter::Segmenter(const std::filesystem::path& weights_path) {
    try {
        auto wf = WeightFile::load(weights_path);

        m_conv1 = load_dsconv_block(wf, "conv1", true);   // 3→16
        m_conv2 = load_dsconv_block(wf, "conv2", true);   // 16→32
        m_conv3 = load_dsconv_block(wf, "conv3", true);   // 32→16
        m_head  = wf.get_conv1x1("head");

        m_loaded = true;
        spdlog::info("Loaded segmenter model");
    } catch (const std::exception& e) {
        spdlog::error("Failed to load segmenter: {}", e.what());
        m_loaded = false;
    }
}

Tensor Segmenter::forward(const Tensor& input) const {
    assert(m_loaded);
    assert(input.c == 3);

    auto x = seg_dsconv_block(input, m_conv1);  // 128×128×16
    x = seg_dsconv_block(x, m_conv2);            // 128×128×32
    x = seg_dsconv_block(x, m_conv3);            // 128×128×16
    x = conv1x1(x, m_head);                     // 128×128×6

    return softmax_channels(x);
}

// ── Softmax ─────────────────────────────────────────────────────

Tensor softmax_channels(const Tensor& x) {
    Tensor out(x.c, x.h, x.w);

    for (int y = 0; y < x.h; ++y) {
        for (int xi = 0; xi < x.w; ++xi) {
            // Find max for numerical stability
            float mx = -std::numeric_limits<float>::infinity();
            for (int ch = 0; ch < x.c; ++ch) {
                mx = std::max(mx, x.at(ch, y, xi));
            }

            float sum = 0.0f;
            for (int ch = 0; ch < x.c; ++ch) {
                float e = std::exp(x.at(ch, y, xi) - mx);
                out.at(ch, y, xi) = e;
                sum += e;
            }

            float inv_sum = 1.0f / sum;
            for (int ch = 0; ch < x.c; ++ch) {
                out.at(ch, y, xi) *= inv_sum;
            }
        }
    }

    return out;
}

// ── CharGridModel ─────────────────────────────────────────────

Tensor CharGridModel::dsconv_block(const Tensor& x, const DSConvBlockWeights& w) const {
    auto out = relu(batch_norm(depthwise_conv3x3(x, w.dw1), w.bn1));
    out = relu(batch_norm(conv1x1(out, w.pw1), w.bn2));
    out = relu(batch_norm(depthwise_conv3x3(out, w.dw2), w.bn3));
    out = batch_norm(conv1x1(out, w.pw2), w.bn4);

    if (w.has_proj) {
        auto res = batch_norm(conv1x1(x, w.res_proj), w.res_bn);
        out = relu(add(out, res));
    } else {
        out = relu(add(out, x));
    }
    return out;
}

CharGridModel::CharGridModel(const std::filesystem::path& weights_path) {
    try {
        auto wf = WeightFile::load(weights_path);

        m_enc1 = load_dsconv_block(wf, "enc1", true);   // 3→32
        m_enc2 = load_dsconv_block(wf, "enc2", true);   // 32→64
        m_enc3 = load_dsconv_block(wf, "enc3", false);   // 64→64

        m_glyph_head = wf.get_conv1x1("glyph_head");
        m_color_head = wf.get_conv1x1("color_head");
        if (wf.has("orient_head.weight")) {
            m_orient_head = wf.get_conv1x1("orient_head");
        }

        m_loaded = true;
        spdlog::info("Loaded CharGridModel: {} glyph classes, {} color channels, orient: {}",
                     m_glyph_head.out_channels, m_color_head.out_channels,
                     m_orient_head.out_channels > 0 ? "yes" : "no");
    } catch (const std::exception& e) {
        spdlog::error("Failed to load CharGridModel: {}", e.what());
        m_loaded = false;
    }
}

CharGridOutput CharGridModel::forward(const Tensor& input) const {
    assert(m_loaded);
    assert(input.c == 3);

    auto x = max_pool2x2(dsconv_block(input, m_enc1));
    x = max_pool2x2(dsconv_block(x, m_enc2));
    x = dsconv_block(x, m_enc3);

    CharGridOutput out;
    out.glyph_logits = conv1x1(x, m_glyph_head);
    out.colors = sigmoid(conv1x1(x, m_color_head));
    if (m_orient_head.out_channels > 0) {
        out.orientation = tanh(conv1x1(x, m_orient_head));
    }
    return out;
}

Scene CharGridModel::to_scene(const CharGridOutput& output,
                               int target_w, int target_h) const {
    Scene scene;
    scene.style_name = "chargrid";
    scene.background_color = "none";

    const auto& glyph_logits = output.glyph_logits;
    const auto& colors = output.colors;
    bool has_orient = output.orientation.c > 0;

    int grid_h = glyph_logits.h;
    int grid_w = glyph_logits.w;
    int n_classes = glyph_logits.c;

    // Render at 4px per cell (matching algorithmic fixed-grid block size)
    constexpr float CELL_PX = 4.0f;
    scene.width  = static_cast<int>(grid_w * CELL_PX);
    scene.height = static_cast<int>(grid_h * CELL_PX);

    scene.primitives.reserve(grid_h * grid_w);

    for (int gy = 0; gy < grid_h; ++gy) {
        for (int gx = 0; gx < grid_w; ++gx) {
            // Argmax over glyph channels
            int best_idx = 0;
            float best_val = glyph_logits.at(0, gy, gx);
            for (int ch = 1; ch < n_classes; ++ch) {
                float v = glyph_logits.at(ch, gy, gx);
                if (v > best_val) {
                    best_val = v;
                    best_idx = ch;
                }
            }

            // Skip space characters
            if (best_idx == 0) continue;

            // Clamp to charset range
            if (best_idx >= CHARGRID_N_GLYPHS) best_idx = CHARGRID_N_GLYPHS - 1;

            // Extract color (raw model output, post-processing done externally)
            auto r = static_cast<uint8_t>(std::clamp(colors.at(0, gy, gx) * 255.0f, 0.0f, 255.0f));
            auto g = static_cast<uint8_t>(std::clamp(colors.at(1, gy, gx) * 255.0f, 0.0f, 255.0f));
            auto b = static_cast<uint8_t>(std::clamp(colors.at(2, gy, gx) * 255.0f, 0.0f, 255.0f));

            Primitive p;
            p.type = PrimitiveType::Glyph;
            p.x = gx * CELL_PX;
            p.y = gy * CELL_PX + CELL_PX;  // baseline offset
            p.size = CELL_PX;
            p.codepoint = CHARGRID_CHARSET[best_idx];
            p.rgba = Primitive::pack_rgba(r, g, b);

            // Orientation from model output (tanh -> [-1, 1], scale to [-pi, pi])
            if (has_orient) {
                p.orientation = output.orientation.at(0, gy, gx) * 3.14159265f;
            }

            scene.primitives.push_back(p);
        }
    }

    return scene;
}

// ── PixelArtModel ─────────────────────────────────────────────

Tensor PixelArtModel::dsconv_block(const Tensor& x, const DSConvBlockWeights& w) const {
    auto out = relu(batch_norm(depthwise_conv3x3(x, w.dw1), w.bn1));
    out = relu(batch_norm(conv1x1(out, w.pw1), w.bn2));
    out = relu(batch_norm(depthwise_conv3x3(out, w.dw2), w.bn3));
    out = batch_norm(conv1x1(out, w.pw2), w.bn4);

    if (w.has_proj) {
        auto res = batch_norm(conv1x1(x, w.res_proj), w.res_bn);
        out = relu(add(out, res));
    } else {
        out = relu(add(out, x));
    }
    return out;
}

PixelArtModel::PixelArtModel(const std::filesystem::path& weights_path) {
    try {
        auto wf = WeightFile::load(weights_path);

        m_enc1 = load_dsconv_block(wf, "enc1", true);   // 3→32
        m_enc2 = load_dsconv_block(wf, "enc2", true);   // 32→64
        m_enc3 = load_dsconv_block(wf, "enc3", false);  // 64→64
        m_enc4 = load_dsconv_block(wf, "enc4", false);  // 64→64

        m_color_fine   = wf.get_conv1x1("color_fine");
        m_color_mid    = wf.get_conv1x1("color_mid");
        m_color_coarse = wf.get_conv1x1("color_coarse");
        m_detail_head  = wf.get_conv1x1("detail_head");

        m_loaded = true;
        spdlog::info("Loaded PixelArtModel");
    } catch (const std::exception& e) {
        spdlog::error("Failed to load PixelArtModel: {}", e.what());
        m_loaded = false;
    }
}

PixelArtOutput PixelArtModel::forward(const Tensor& input) const {
    assert(m_loaded);
    assert(input.c == 3);

    auto x = max_pool2x2(dsconv_block(input, m_enc1));   // /2
    auto f2 = max_pool2x2(dsconv_block(x, m_enc2));      // /4 (fine features)
    auto f3 = max_pool2x2(dsconv_block(f2, m_enc3));     // /8 (mid features)
    auto f4 = max_pool2x2(dsconv_block(f3, m_enc4));     // /16 (coarse features)

    PixelArtOutput out;
    out.color_fine   = sigmoid(conv1x1(f2, m_color_fine));    // 3 × H/4 × W/4
    out.color_mid    = sigmoid(conv1x1(f3, m_color_mid));     // 3 × H/8 × W/8
    out.color_coarse = sigmoid(conv1x1(f4, m_color_coarse));  // 3 × H/16 × W/16
    out.detail       = sigmoid(conv1x1(f2, m_detail_head));   // 1 × H/4 × W/4
    return out;
}

Scene PixelArtModel::to_scene(const PixelArtOutput& output,
                               int target_w, int target_h) const {
    Scene scene;
    scene.style_name = "pixelart";
    scene.background_color = "#000000";

    int fine_h = output.color_fine.h;
    int fine_w = output.color_fine.w;

    // Scale from grid to target pixels
    float sx = static_cast<float>(target_w) / (fine_w * 4.0f);
    float sy = static_cast<float>(target_h) / (fine_h * 4.0f);

    scene.width  = target_w;
    scene.height = target_h;
    scene.primitives.reserve(fine_h * fine_w);

    // Track which coarse/mid blocks are already emitted
    int mid_h = output.color_mid.h;
    int mid_w = output.color_mid.w;
    int coarse_h = output.color_coarse.h;
    int coarse_w = output.color_coarse.w;

    // Flags: 0=not emitted, 1=emitted
    std::vector<uint8_t> mid_done(mid_h * mid_w, 0);
    std::vector<uint8_t> coarse_done(coarse_h * coarse_w, 0);

    for (int fy = 0; fy < fine_h; ++fy) {
        for (int fx = 0; fx < fine_w; ++fx) {
            float det = output.detail.at(0, fy, fx);

            if (det < 0.33f) {
                // Coarse: 16x16 px block
                int cy = fy / 4;
                int cx = fx / 4;
                if (cy >= coarse_h) cy = coarse_h - 1;
                if (cx >= coarse_w) cx = coarse_w - 1;
                if (coarse_done[cy * coarse_w + cx]) continue;
                coarse_done[cy * coarse_w + cx] = 1;

                auto r = static_cast<uint8_t>(std::clamp(output.color_coarse.at(0, cy, cx) * 255.0f, 0.0f, 255.0f));
                auto g = static_cast<uint8_t>(std::clamp(output.color_coarse.at(1, cy, cx) * 255.0f, 0.0f, 255.0f));
                auto b = static_cast<uint8_t>(std::clamp(output.color_coarse.at(2, cy, cx) * 255.0f, 0.0f, 255.0f));

                Primitive p;
                p.type = PrimitiveType::Rect;
                p.x = cx * 16.0f * sx;
                p.y = cy * 16.0f * sy;
                p.width  = 16.0f * sx;
                p.height = 16.0f * sy;
                p.rgba = Primitive::pack_rgba(r, g, b);
                scene.primitives.push_back(p);

            } else if (det < 0.66f) {
                // Mid: 8x8 px block
                int my = fy / 2;
                int mx = fx / 2;
                if (my >= mid_h) my = mid_h - 1;
                if (mx >= mid_w) mx = mid_w - 1;
                if (mid_done[my * mid_w + mx]) continue;
                mid_done[my * mid_w + mx] = 1;

                auto r = static_cast<uint8_t>(std::clamp(output.color_mid.at(0, my, mx) * 255.0f, 0.0f, 255.0f));
                auto g = static_cast<uint8_t>(std::clamp(output.color_mid.at(1, my, mx) * 255.0f, 0.0f, 255.0f));
                auto b = static_cast<uint8_t>(std::clamp(output.color_mid.at(2, my, mx) * 255.0f, 0.0f, 255.0f));

                Primitive p;
                p.type = PrimitiveType::Rect;
                p.x = mx * 8.0f * sx;
                p.y = my * 8.0f * sy;
                p.width  = 8.0f * sx;
                p.height = 8.0f * sy;
                p.rgba = Primitive::pack_rgba(r, g, b);
                scene.primitives.push_back(p);

            } else {
                // Fine: 4x4 px block
                auto r = static_cast<uint8_t>(std::clamp(output.color_fine.at(0, fy, fx) * 255.0f, 0.0f, 255.0f));
                auto g = static_cast<uint8_t>(std::clamp(output.color_fine.at(1, fy, fx) * 255.0f, 0.0f, 255.0f));
                auto b = static_cast<uint8_t>(std::clamp(output.color_fine.at(2, fy, fx) * 255.0f, 0.0f, 255.0f));

                Primitive p;
                p.type = PrimitiveType::Rect;
                p.x = fx * 4.0f * sx;
                p.y = fy * 4.0f * sy;
                p.width  = 4.0f * sx;
                p.height = 4.0f * sy;
                p.rgba = Primitive::pack_rgba(r, g, b);
                scene.primitives.push_back(p);
            }
        }
    }

    return scene;
}

// ── MangaModel ────────────────────────────────────────────────

Tensor MangaModel::dsconv_block(const Tensor& x, const DSConvBlockWeights& w) const {
    auto out = relu(batch_norm(depthwise_conv3x3(x, w.dw1), w.bn1));
    out = relu(batch_norm(conv1x1(out, w.pw1), w.bn2));
    out = relu(batch_norm(depthwise_conv3x3(out, w.dw2), w.bn3));
    out = batch_norm(conv1x1(out, w.pw2), w.bn4);

    if (w.has_proj) {
        auto res = batch_norm(conv1x1(x, w.res_proj), w.res_bn);
        out = relu(add(out, res));
    } else {
        out = relu(add(out, x));
    }
    return out;
}

Tensor MangaModel::se_block(const Tensor& x, const SEWeights& w) const {
    auto s = global_avg_pool(x);
    s = relu(fc(s, w.fc1));
    s = sigmoid(fc(s, w.fc2));

    Tensor out(x.c, x.h, x.w);
    int hw = x.h * x.w;
    for (int ch = 0; ch < x.c; ++ch) {
        float scale = s.data[ch];
        const float* src = x.channel_ptr(ch);
        float* dst = out.channel_ptr(ch);
        for (int i = 0; i < hw; ++i) {
            dst[i] = src[i] * scale;
        }
    }
    return out;
}

MangaModel::MangaModel(const std::filesystem::path& weights_path) {
    try {
        auto wf = WeightFile::load(weights_path);

        m_enc1 = load_dsconv_block(wf, "enc1", true);  // 3→24
        m_enc2 = load_dsconv_block(wf, "enc2", true);  // 24→48
        m_enc3 = load_dsconv_block(wf, "enc3", true);  // 48→96

        m_bottleneck = load_dsconv_block(wf, "bottleneck", true);  // 96→128
        m_se.fc1 = wf.get_fc("se.fc1");
        m_se.fc2 = wf.get_fc("se.fc2");

        m_dec3_reduce    = wf.get_conv1x1("dec3.reduce");
        m_dec3_reduce_bn = wf.get_bn("dec3.reduce_bn");
        m_dec3 = load_dsconv_block(wf, "dec3", false);  // 96→96

        m_dec2_reduce    = wf.get_conv1x1("dec2.reduce");
        m_dec2_reduce_bn = wf.get_bn("dec2.reduce_bn");
        m_dec2 = load_dsconv_block(wf, "dec2", false);  // 48→48

        m_dec1_reduce    = wf.get_conv1x1("dec1.reduce");
        m_dec1_reduce_bn = wf.get_bn("dec1.reduce_bn");
        m_dec1 = load_dsconv_block(wf, "dec1", false);  // 24→24

        m_head_conv = wf.get_conv1x1("head.conv");

        m_loaded = true;
        spdlog::info("Loaded MangaModel");
    } catch (const std::exception& e) {
        spdlog::error("Failed to load MangaModel: {}", e.what());
        m_loaded = false;
    }
}

Tensor MangaModel::forward(const Tensor& input) const {
    assert(m_loaded);
    assert(input.c == 3);

    // Encoder
    auto e1 = dsconv_block(input, m_enc1);   // 256×256×24
    auto p1 = max_pool2x2(e1);              // 128×128×24

    auto e2 = dsconv_block(p1, m_enc2);     // 128×128×48
    auto p2 = max_pool2x2(e2);             // 64×64×48

    auto e3 = dsconv_block(p2, m_enc3);     // 64×64×96
    auto p3 = max_pool2x2(e3);             // 32×32×96

    // Bottleneck + SE
    auto bn = dsconv_block(p3, m_bottleneck);  // 32×32×128
    bn = se_block(bn, m_se);

    // Decoder with skip connections
    auto u3 = concat_channels(upsample2x(bn), e3);              // 64×64×224
    auto d3 = relu(batch_norm(conv1x1(u3, m_dec3_reduce), m_dec3_reduce_bn));
    d3 = dsconv_block(d3, m_dec3);                               // 64×64×96

    auto u2 = concat_channels(upsample2x(d3), e2);              // 128×128×144
    auto d2 = relu(batch_norm(conv1x1(u2, m_dec2_reduce), m_dec2_reduce_bn));
    d2 = dsconv_block(d2, m_dec2);                               // 128×128×48

    auto u1 = concat_channels(upsample2x(d2), e1);              // 256×256×72
    auto d1 = relu(batch_norm(conv1x1(u1, m_dec1_reduce), m_dec1_reduce_bn));
    d1 = dsconv_block(d1, m_dec1);                               // 256×256×24

    return sigmoid(conv1x1(d1, m_head_conv));  // 256×256×3
}

// ── MangaModelV2 ──────────────────────────────────────────────

Tensor MangaModelV2::dsconv_block(const Tensor& x, const DSConvBlockWeights& w) const {
    auto out = relu(batch_norm(depthwise_conv3x3(x, w.dw1), w.bn1));
    out = relu(batch_norm(conv1x1(out, w.pw1), w.bn2));
    out = relu(batch_norm(depthwise_conv3x3(out, w.dw2), w.bn3));
    out = batch_norm(conv1x1(out, w.pw2), w.bn4);

    if (w.has_proj) {
        auto res = batch_norm(conv1x1(x, w.res_proj), w.res_bn);
        out = relu(add(out, res));
    } else {
        out = relu(add(out, x));
    }
    return out;
}

Tensor MangaModelV2::se_block(const Tensor& x, const SEWeights& w) const {
    auto s = global_avg_pool(x);
    s = relu(fc(s, w.fc1));
    s = sigmoid(fc(s, w.fc2));

    Tensor out(x.c, x.h, x.w);
    int hw = x.h * x.w;
    for (int ch = 0; ch < x.c; ++ch) {
        float scale = s.data[ch];
        const float* src = x.channel_ptr(ch);
        float* dst = out.channel_ptr(ch);
        for (int i = 0; i < hw; ++i) {
            dst[i] = src[i] * scale;
        }
    }
    return out;
}

Tensor MangaModelV2::sft_modulate(const Tensor& dec, const Tensor& enc,
                                    const SFTWeights& w) const {
    auto gamma = sigmoid(conv1x1(enc, w.gamma_conv));
    auto beta = conv1x1(enc, w.beta_conv);
    return add(multiply(dec, gamma), beta);
}

MangaModelV2::MangaModelV2(const std::filesystem::path& weights_path) {
    try {
        auto wf = WeightFile::load(weights_path);

        // Encoder
        m_enc1 = load_dsconv_block(wf, "enc1", true);  // 3→24
        m_enc2 = load_dsconv_block(wf, "enc2", true);  // 24→48
        m_enc3 = load_dsconv_block(wf, "enc3", true);  // 48→96

        // Bottleneck + SE
        m_bottleneck = load_dsconv_block(wf, "bottleneck", true);  // 96→128
        m_se.fc1 = wf.get_fc("se.fc1");
        m_se.fc2 = wf.get_fc("se.fc2");

        // Texture injection
        {
            const auto& embed = wf.tensors.at("texture.embed");
            // embed shape: [1, 8, 32, 32] — flatten to [8, 32, 32]
            m_texture_embed = Tensor(
                static_cast<int>(embed.shape[1]),
                static_cast<int>(embed.shape[2]),
                static_cast<int>(embed.shape[3]));
            m_texture_embed.data = embed.data;
        }
        m_texture_proj = wf.get_conv1x1("texture.proj");

        // Decoder stages
        m_dec3_proj    = wf.get_conv1x1("dec3.proj");
        m_dec3_proj_bn = wf.get_bn("dec3.proj_bn");
        m_sft3.gamma_conv = wf.get_conv1x1("sft3.gamma_conv");
        m_sft3.beta_conv  = wf.get_conv1x1("sft3.beta_conv");
        m_dec3 = load_dsconv_block(wf, "dec3", false);

        m_dec2_proj    = wf.get_conv1x1("dec2.proj");
        m_dec2_proj_bn = wf.get_bn("dec2.proj_bn");
        m_sft2.gamma_conv = wf.get_conv1x1("sft2.gamma_conv");
        m_sft2.beta_conv  = wf.get_conv1x1("sft2.beta_conv");
        m_dec2 = load_dsconv_block(wf, "dec2", false);

        m_dec1_proj    = wf.get_conv1x1("dec1.proj");
        m_dec1_proj_bn = wf.get_bn("dec1.proj_bn");
        m_sft1.gamma_conv = wf.get_conv1x1("sft1.gamma_conv");
        m_sft1.beta_conv  = wf.get_conv1x1("sft1.beta_conv");
        m_dec1 = load_dsconv_block(wf, "dec1", false);

        // Decomposed head
        m_line_conv = wf.get_conv1x1("head.line_conv");
        m_tone_conv = wf.get_conv1x1("head.tone_conv");

        // SoftThreshold params
        if (wf.has("head.line_act.bias")) {
            m_line_bias = wf.tensors.at("head.line_act.bias").data[0];
        }
        if (wf.has("head.line_act.log_temp")) {
            m_line_log_temp = wf.tensors.at("head.line_act.log_temp").data[0];
        }

        m_loaded = true;
        spdlog::info("Loaded MangaModelV2");
    } catch (const std::exception& e) {
        spdlog::error("Failed to load MangaModelV2: {}", e.what());
        m_loaded = false;
    }
}

MangaV2Output MangaModelV2::forward_decomposed(const Tensor& input) const {
    assert(m_loaded);
    assert(input.c == 3);

    // Encoder
    auto e1 = dsconv_block(input, m_enc1);   // 256×256×24
    auto e2 = dsconv_block(max_pool2x2(e1), m_enc2);  // 128×128×48
    auto e3 = dsconv_block(max_pool2x2(e2), m_enc3);  // 64×64×96

    // Bottleneck + SE + texture
    auto bn = dsconv_block(max_pool2x2(e3), m_bottleneck);  // 32×32×128
    bn = se_block(bn, m_se);

    // Texture injection: proj(embed) + bottleneck
    // m_texture_embed is 8×32×32, need to match spatial size
    auto tex = conv1x1(m_texture_embed, m_texture_proj);  // 128×32×32
    // If spatial size doesn't match (input not 256×256), skip resize for now
    // Standard path: bottleneck is 32×32 when input is 256×256
    if (tex.h == bn.h && tex.w == bn.w) {
        bn = add(bn, tex);
    }

    // Decoder with SFT
    auto d3 = relu(batch_norm(conv1x1(upsample2x(bn), m_dec3_proj), m_dec3_proj_bn));
    d3 = sft_modulate(d3, e3, m_sft3);
    d3 = dsconv_block(d3, m_dec3);   // 64×64×96

    auto d2 = relu(batch_norm(conv1x1(upsample2x(d3), m_dec2_proj), m_dec2_proj_bn));
    d2 = sft_modulate(d2, e2, m_sft2);
    d2 = dsconv_block(d2, m_dec2);   // 128×128×48

    auto d1 = relu(batch_norm(conv1x1(upsample2x(d2), m_dec1_proj), m_dec1_proj_bn));
    d1 = sft_modulate(d1, e1, m_sft1);
    d1 = dsconv_block(d1, m_dec1);   // 256×256×24

    // Decomposed head
    auto line_raw = conv1x1(d1, m_line_conv);  // 1×H×W
    // SoftThreshold: sigmoid(T * (x - bias))
    float T = std::min(std::exp(m_line_log_temp), 20.0f);
    {
        for (auto& v : line_raw.data) {
            v = 1.0f / (1.0f + std::exp(-T * (v - m_line_bias)));
        }
    }

    auto tone = sigmoid(conv1x1(d1, m_tone_conv));  // 1×H×W

    // gray = (1 - line) * tone
    Tensor one_minus_line(1, line_raw.h, line_raw.w);
    for (int i = 0; i < line_raw.size(); ++i) {
        one_minus_line.data[i] = 1.0f - line_raw.data[i];
    }
    auto gray = multiply(one_minus_line, tone);

    MangaV2Output out;
    out.image = expand_channels(gray, 3);
    out.line_mask = line_raw;
    out.tone_map = tone;
    return out;
}

Tensor MangaModelV2::forward(const Tensor& input) const {
    return forward_decomposed(input).image;
}

} // namespace lumina::neural
