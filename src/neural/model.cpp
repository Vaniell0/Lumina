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

    auto read_string = [&](uint32_t len) -> std::string {
        std::string s(len, '\0');
        f.read(s.data(), len);
        return s;
    };

    // Header
    uint32_t magic = read_u32();
    if (magic != LMW_MAGIC)
        throw std::runtime_error("Invalid .lmw magic in " + path.string());

    uint32_t version = read_u32();
    if (version != LMW_VERSION_1 && version != LMW_VERSION_2)
        throw std::runtime_error("Unsupported .lmw version: " + std::to_string(version));

    WeightFile wf;
    wf.version = version;

    // v2: read metadata section before layers
    if (version == LMW_VERSION_2) {
        uint32_t n_meta = read_u32();
        for (uint32_t i = 0; i < n_meta; ++i) {
            uint32_t key_len = read_u32();
            std::string key = read_string(key_len);
            uint32_t val_len = read_u32();
            std::string val = read_string(val_len);
            wf.metadata[key] = val;
        }
    }

    uint32_t n_layers = read_u32();

    for (uint32_t i = 0; i < n_layers; ++i) {
        WeightTensor wt;

        uint32_t name_len = read_u32();
        wt.name = read_string(name_len);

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

// ── MangaModelUnified ─────────────────────────────────────────

Tensor MangaModelUnified::dsconv_block(const Tensor& x, const DSConvBlockWeights& w) const {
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

Tensor MangaModelUnified::se_block(const Tensor& x, const SEWeights& w) const {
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

Tensor MangaModelUnified::sft_modulate(const Tensor& dec, const Tensor& enc,
                                         const SFTWeights& w) const {
    auto gamma = sigmoid(conv1x1(enc, w.gamma_conv));
    auto beta = conv1x1(enc, w.beta_conv);
    return add(multiply(dec, gamma), beta);
}

Tensor MangaModelUnified::compute_sobel(const Tensor& rgb) const {
    // rgb is 3×H×W. Compute grayscale, then Sobel Gx/Gy, then magnitude.
    int H = rgb.h, W = rgb.w;
    // Grayscale = mean of 3 channels
    Tensor gray(1, H, W, 0.0f);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            gray.at(0, y, x) = (rgb.at(0, y, x) + rgb.at(1, y, x) + rgb.at(2, y, x)) / 3.0f;
        }
    }

    // Sobel kernels
    static constexpr float SX[3][3] = {{-1,0,1},{-2,0,2},{-1,0,1}};
    static constexpr float SY[3][3] = {{-1,-2,-1},{0,0,0},{1,2,1}};

    Tensor edges(1, H, W, 0.0f);
    float max_val = 0.0f;
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            float gx = 0.0f, gy = 0.0f;
            for (int ky = 0; ky < 3; ++ky) {
                int iy = y + ky - 1;
                if (iy < 0 || iy >= H) continue;
                for (int kx = 0; kx < 3; ++kx) {
                    int ix = x + kx - 1;
                    if (ix < 0 || ix >= W) continue;
                    float v = gray.at(0, iy, ix);
                    gx += v * SX[ky][kx];
                    gy += v * SY[ky][kx];
                }
            }
            float mag = std::sqrt(gx * gx + gy * gy + 1e-8f);
            edges.at(0, y, x) = mag;
            if (mag > max_val) max_val = mag;
        }
    }

    // Normalize to [0, 1]
    if (max_val > 1e-8f) {
        float inv = 1.0f / max_val;
        for (auto& v : edges.data) v *= inv;
    }

    // Concat: 3ch RGB + 1ch edges → 4ch
    return concat_channels(rgb, edges);
}

static MangaConfig parse_manga_config(const WeightFile& wf) {
    MangaConfig cfg;
    cfg.in_channels        = wf.meta_int("in_channels", 3);
    cfg.bottleneck_channels = wf.meta_int("bottleneck_channels", 128);
    cfg.has_se_encoder     = wf.meta_bool("has_se_encoder");
    cfg.has_dilated        = wf.meta_bool("has_dilated");
    cfg.dilated_rate       = wf.meta_int("dilated_rate", 2);
    cfg.has_texture        = wf.meta_bool("has_texture");
    cfg.sobel_input        = wf.meta_bool("sobel_input");

    // Parse encoder channels "32,64,96"
    auto enc_str = wf.meta("encoder_channels", "24,48,96");
    {
        int idx = 0;
        std::string token;
        for (char ch : enc_str) {
            if (ch == ',') {
                if (idx < 3) cfg.enc_channels[idx++] = std::stoi(token);
                token.clear();
            } else {
                token += ch;
            }
        }
        if (!token.empty() && idx < 3) cfg.enc_channels[idx] = std::stoi(token);
    }

    auto dec_type = wf.meta("decoder_type", "concat");
    cfg.use_sft = (dec_type == "sft");

    auto head_type = wf.meta("head_type", "sigmoid");
    cfg.decomposed_head = (head_type == "decomposed");

    // V4 attention fields
    auto bn_type = wf.meta("bottleneck_type", "se");
    cfg.has_bottleneck_se = (bn_type == "se");
    cfg.has_attention     = wf.meta_bool("has_attention");
    cfg.n_attention_blocks = wf.meta_int("n_attention_blocks", 0);
    cfg.attention_heads   = wf.meta_int("attention_heads", 4);
    cfg.has_skip_proj     = wf.meta_bool("has_skip_proj");

    return cfg;
}

Tensor MangaModelUnified::attention_block(const Tensor& x,
                                             const LightAttentionWeights& w) const {
    int C = x.c, H = x.h, W = x.w;
    int N = H * W;

    // 1. Pre-norm
    auto z = batch_norm(x, w.norm1);

    // 2. QK and V projections (1x1 conv)
    auto qk_proj = conv1x1(z, w.qk);   // C×H×W
    auto v_proj  = conv1x1(z, w.v);     // C×H×W

    // 3. Multi-head self-attention with shared Q=K
    //    heads = attention_heads, head_dim = C / heads
    int heads = m_cfg.attention_heads;
    int head_dim = C / heads;
    float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    // Output accumulator
    Tensor attn_out(C, H, W);

    for (int h = 0; h < heads; ++h) {
        int ch_start = h * head_dim;

        // Compute attention matrix: A[i][j] = sum_d(Q[i,d] * K[j,d]) * scale
        // Q = K = qk_proj channels [ch_start .. ch_start+head_dim)
        // Flattened spatial: token i = (y_i, x_i), index = y*W + x
        std::vector<float> attn(N * N);
        for (int i = 0; i < N; ++i) {
            int iy = i / W, ix = i % W;
            for (int j = 0; j < N; ++j) {
                int jy = j / W, jx = j % W;
                float dot = 0.0f;
                for (int d = 0; d < head_dim; ++d) {
                    float qi = qk_proj.at(ch_start + d, iy, ix);
                    float kj = qk_proj.at(ch_start + d, jy, jx);
                    dot += qi * kj;
                }
                attn[i * N + j] = dot * scale;
            }
        }

        // Softmax along each row
        for (int i = 0; i < N; ++i) {
            float* row = attn.data() + i * N;
            float mx = *std::max_element(row, row + N);
            float sum = 0.0f;
            for (int j = 0; j < N; ++j) {
                row[j] = std::exp(row[j] - mx);
                sum += row[j];
            }
            float inv = 1.0f / sum;
            for (int j = 0; j < N; ++j) {
                row[j] *= inv;
            }
        }

        // Multiply by V: out[i, d] = sum_j attn[i,j] * V[j, d]
        for (int d = 0; d < head_dim; ++d) {
            int ch = ch_start + d;
            for (int i = 0; i < N; ++i) {
                int iy = i / W, ix = i % W;
                float sum = 0.0f;
                const float* row = attn.data() + i * N;
                for (int j = 0; j < N; ++j) {
                    int jy = j / W, jx = j % W;
                    sum += row[j] * v_proj.at(ch, jy, jx);
                }
                attn_out.at(ch, iy, ix) = sum;
            }
        }
    }

    // 4. Output projection + residual
    auto projected = conv1x1(attn_out, w.proj);
    auto x1 = add(x, projected);

    // 5. FFN: norm2 → DWConv3x3 → ReLU → PW Conv1x1 → residual
    auto z2 = batch_norm(x1, w.norm2);
    auto ffn_out = conv1x1(relu(depthwise_conv3x3(z2, w.dw)), w.pw);
    return add(x1, ffn_out);
}

MangaModelUnified::MangaModelUnified(const std::filesystem::path& weights_path) {
    try {
        auto wf = WeightFile::load(weights_path);

        if (wf.version != LMW_VERSION_2) {
            throw std::runtime_error("MangaModelUnified requires LMW v2 format");
        }

        m_cfg = parse_manga_config(wf);

        // v2 uses PyTorch names directly:
        //   bottleneck.block.X  (not bottleneck.X)
        //   bottleneck.se.X     (not se.X)
        //   dec3_proj.X         (not dec3.proj.X)
        //   dec3_proj_bn.X      (not dec3.proj_bn.X)
        //   head_conv.X / head.0.X  (not head.conv.X) — V1
        //   head.line_conv.X    — V2/V3

        // Encoder
        m_enc1 = load_dsconv_block(wf, "enc1", true);   // in_ch → c0
        m_enc2 = load_dsconv_block(wf, "enc2", true);   // c0 → c1
        m_enc3 = load_dsconv_block(wf, "enc3", true);   // c1 → c2

        // Optional encoder SE blocks
        if (m_cfg.has_se_encoder) {
            m_enc2_se.fc1 = wf.get_fc("enc2_se.fc1");
            m_enc2_se.fc2 = wf.get_fc("enc2_se.fc2");
            m_enc3_se.fc1 = wf.get_fc("enc3_se.fc1");
            m_enc3_se.fc2 = wf.get_fc("enc3_se.fc2");
        }

        // Optional dilated conv
        if (m_cfg.has_dilated) {
            m_dilated.dw  = wf.get_dwconv("dilated.dw");
            m_dilated.bn1 = wf.get_bn("dilated.bn1");
            m_dilated.pw  = wf.get_conv1x1("dilated.pw");
            m_dilated.bn2 = wf.get_bn("dilated.bn2");
        }

        // Bottleneck
        if (m_cfg.has_attention) {
            // V4: plain DSConvBlock (no .block. prefix), no SE
            bool bn_has_proj = (m_cfg.enc_channels[2] != m_cfg.bottleneck_channels);
            m_bottleneck = load_dsconv_block(wf, "bottleneck", bn_has_proj);

            // Attention blocks
            for (int i = 0; i < m_cfg.n_attention_blocks; ++i) {
                std::string prefix = "attn" + std::to_string(i + 1);
                LightAttentionWeights aw;
                aw.norm1 = wf.get_bn(prefix + ".norm1");
                aw.qk    = wf.get_conv1x1(prefix + ".qk");
                aw.v     = wf.get_conv1x1(prefix + ".v");
                aw.proj  = wf.get_conv1x1(prefix + ".proj");
                aw.norm2 = wf.get_bn(prefix + ".norm2");
                aw.dw    = wf.get_dwconv(prefix + ".dw");
                aw.pw    = wf.get_conv1x1(prefix + ".pw");
                m_attn_blocks.push_back(std::move(aw));
            }

            // Skip projections
            if (m_cfg.has_skip_proj) {
                m_skip3_proj = wf.get_conv1x1("skip3_proj");
                m_skip2_proj = wf.get_conv1x1("skip2_proj");
            }
        } else {
            // V1/V2/V3: BottleneckBlock (bottleneck.block.X + SE)
            m_bottleneck = load_dsconv_block(wf, "bottleneck.block", true);
            m_se.fc1 = wf.get_fc("bottleneck.se.fc1");
            m_se.fc2 = wf.get_fc("bottleneck.se.fc2");
        }

        // Optional texture injection
        if (m_cfg.has_texture) {
            const auto& embed = wf.tensors.at("texture.embed");
            m_texture_embed = Tensor(
                static_cast<int>(embed.shape[1]),
                static_cast<int>(embed.shape[2]),
                static_cast<int>(embed.shape[3]));
            m_texture_embed.data = embed.data;
            m_texture_proj = wf.get_conv1x1("texture.proj");
        }

        // Decoder
        if (m_cfg.use_sft) {
            // SFT decoder (V2/V3) — PyTorch names: dec3_proj, dec3_proj_bn, sft3
            m_dec3_proj    = wf.get_conv1x1("dec3_proj");
            m_dec3_proj_bn = wf.get_bn("dec3_proj_bn");
            m_sft3.gamma_conv = wf.get_conv1x1("sft3.gamma_conv");
            m_sft3.beta_conv  = wf.get_conv1x1("sft3.beta_conv");
            m_dec3 = load_dsconv_block(wf, "dec3", false);

            m_dec2_proj    = wf.get_conv1x1("dec2_proj");
            m_dec2_proj_bn = wf.get_bn("dec2_proj_bn");
            m_sft2.gamma_conv = wf.get_conv1x1("sft2.gamma_conv");
            m_sft2.beta_conv  = wf.get_conv1x1("sft2.beta_conv");
            m_dec2 = load_dsconv_block(wf, "dec2", false);

            m_dec1_proj    = wf.get_conv1x1("dec1_proj");
            m_dec1_proj_bn = wf.get_bn("dec1_proj_bn");
            m_sft1.gamma_conv = wf.get_conv1x1("sft1.gamma_conv");
            m_sft1.beta_conv  = wf.get_conv1x1("sft1.beta_conv");
            m_dec1 = load_dsconv_block(wf, "dec1", false);
        } else {
            // Concat decoder (V1) — PyTorch names: dec3_reduce, dec3_reduce_bn
            m_dec3_reduce    = wf.get_conv1x1("dec3_reduce");
            m_dec3_reduce_bn = wf.get_bn("dec3_reduce_bn");
            m_dec3 = load_dsconv_block(wf, "dec3", false);

            m_dec2_reduce    = wf.get_conv1x1("dec2_reduce");
            m_dec2_reduce_bn = wf.get_bn("dec2_reduce_bn");
            m_dec2 = load_dsconv_block(wf, "dec2", false);

            m_dec1_reduce    = wf.get_conv1x1("dec1_reduce");
            m_dec1_reduce_bn = wf.get_bn("dec1_reduce_bn");
            m_dec1 = load_dsconv_block(wf, "dec1", false);
        }

        // Head
        if (m_cfg.decomposed_head) {
            m_line_conv = wf.get_conv1x1("head.line_conv");
            m_tone_conv = wf.get_conv1x1("head.tone_conv");
            if (wf.has("head.line_act.bias"))
                m_line_bias = wf.tensors.at("head.line_act.bias").data[0];
            if (wf.has("head.line_act.log_temp"))
                m_line_log_temp = wf.tensors.at("head.line_act.log_temp").data[0];
        } else {
            // V1 MangaNet: head_conv (PyTorch name)
            m_head_conv = wf.get_conv1x1("head_conv");
        }

        m_loaded = true;
        spdlog::info("Loaded MangaModelUnified (in_ch={}, enc=[{},{},{}], bn={}, sft={}, "
                     "dilated={}, se_enc={}, texture={}, attn={}×{}, skip_proj={}, head={})",
                     m_cfg.in_channels,
                     m_cfg.enc_channels[0], m_cfg.enc_channels[1], m_cfg.enc_channels[2],
                     m_cfg.bottleneck_channels,
                     m_cfg.use_sft, m_cfg.has_dilated, m_cfg.has_se_encoder,
                     m_cfg.has_texture,
                     m_cfg.n_attention_blocks, m_cfg.attention_heads,
                     m_cfg.has_skip_proj,
                     m_cfg.decomposed_head ? "decomposed" : "sigmoid");
    } catch (const std::exception& e) {
        spdlog::error("Failed to load MangaModelUnified: {}", e.what());
        m_loaded = false;
    }
}

MangaV2Output MangaModelUnified::forward_decomposed(const Tensor& input) const {
    assert(m_loaded);

    // Sobel input if needed
    Tensor x = input;
    if (m_cfg.sobel_input && input.c == 3) {
        x = compute_sobel(input);
    }

    // Encoder
    auto e1 = dsconv_block(x, m_enc1);
    auto e2 = dsconv_block(max_pool2x2(e1), m_enc2);
    if (m_cfg.has_se_encoder) e2 = se_block(e2, m_enc2_se);

    auto e3 = dsconv_block(max_pool2x2(e2), m_enc3);
    if (m_cfg.has_se_encoder) e3 = se_block(e3, m_enc3_se);

    // Optional dilated conv
    if (m_cfg.has_dilated) {
        auto d_out = relu(batch_norm(
            depthwise_conv3x3_dilated(e3, m_dilated.dw, m_cfg.dilated_rate), m_dilated.bn1));
        d_out = relu(batch_norm(conv1x1(d_out, m_dilated.pw), m_dilated.bn2));
        e3 = add(d_out, e3);  // residual
    }

    // Bottleneck
    auto bn = dsconv_block(max_pool2x2(e3), m_bottleneck);

    if (m_cfg.has_attention) {
        // V4: spatial self-attention blocks (no SE, no texture)
        for (const auto& aw : m_attn_blocks) {
            bn = attention_block(bn, aw);
        }
    } else {
        // V1-V3: SE + optional texture
        bn = se_block(bn, m_se);
        if (m_cfg.has_texture && !m_texture_embed.empty()) {
            auto tex = conv1x1(m_texture_embed, m_texture_proj);
            if (tex.h == bn.h && tex.w == bn.w) {
                bn = add(bn, tex);
            }
        }
    }

    // Decoder
    Tensor d3, d2, d1;
    if (m_cfg.use_sft) {
        // SFT decoder
        d3 = relu(batch_norm(conv1x1(upsample2x(bn), m_dec3_proj), m_dec3_proj_bn));
        if (m_cfg.has_skip_proj) {
            d3 = sft_modulate(d3, conv1x1(e3, m_skip3_proj), m_sft3);
        } else {
            d3 = sft_modulate(d3, e3, m_sft3);
        }
        d3 = dsconv_block(d3, m_dec3);

        d2 = relu(batch_norm(conv1x1(upsample2x(d3), m_dec2_proj), m_dec2_proj_bn));
        if (m_cfg.has_skip_proj) {
            d2 = sft_modulate(d2, conv1x1(e2, m_skip2_proj), m_sft2);
        } else {
            d2 = sft_modulate(d2, e2, m_sft2);
        }
        d2 = dsconv_block(d2, m_dec2);

        d1 = relu(batch_norm(conv1x1(upsample2x(d2), m_dec1_proj), m_dec1_proj_bn));
        d1 = sft_modulate(d1, e1, m_sft1);  // enc1=32ch, dec1=32ch — no projection needed
        d1 = dsconv_block(d1, m_dec1);
    } else {
        // Concat decoder
        auto u3 = concat_channels(upsample2x(bn), e3);
        d3 = relu(batch_norm(conv1x1(u3, m_dec3_reduce), m_dec3_reduce_bn));
        d3 = dsconv_block(d3, m_dec3);

        auto u2 = concat_channels(upsample2x(d3), e2);
        d2 = relu(batch_norm(conv1x1(u2, m_dec2_reduce), m_dec2_reduce_bn));
        d2 = dsconv_block(d2, m_dec2);

        auto u1 = concat_channels(upsample2x(d2), e1);
        d1 = relu(batch_norm(conv1x1(u1, m_dec1_reduce), m_dec1_reduce_bn));
        d1 = dsconv_block(d1, m_dec1);
    }

    // Head
    if (m_cfg.decomposed_head) {
        auto line_raw = conv1x1(d1, m_line_conv);  // 1×H×W
        // SoftThreshold: sigmoid(T * (x - bias))
        float T = std::min(std::exp(m_line_log_temp), 20.0f);
        for (auto& v : line_raw.data) {
            v = 1.0f / (1.0f + std::exp(-T * (v - m_line_bias)));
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
    } else {
        auto img = sigmoid(conv1x1(d1, m_head_conv));
        MangaV2Output out;
        out.image = img;
        return out;
    }
}

Tensor MangaModelUnified::forward(const Tensor& input) const {
    return forward_decomposed(input).image;
}

} // namespace lumina::neural
