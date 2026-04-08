#include "lumina/compositor.hpp"

#include <algorithm>
#include <cmath>
#include <opencv2/imgproc.hpp>

namespace lumina {

// ── StyleMap ────────────────────────────────────────────────────

StyleId StyleMap::dominant(int y, int x) const {
    int idx = y * w + x;
    int best = 0;
    float best_val = style_probs[0][idx];
    for (int s = 1; s < NUM_STYLES; ++s) {
        if (style_probs[s][idx] > best_val) {
            best_val = style_probs[s][idx];
            best = s;
        }
    }
    return static_cast<StyleId>(best);
}

StyleMap StyleMap::from_tensor(const neural::Tensor& t) {
    StyleMap sm;
    sm.h = t.h;
    sm.w = t.w;
    int hw = t.h * t.w;
    for (int s = 0; s < NUM_STYLES; ++s) {
        sm.style_probs[s].resize(hw);
        std::copy(t.channel_ptr(s), t.channel_ptr(s) + hw,
                  sm.style_probs[s].begin());
    }
    return sm;
}

// ── Helpers ─────────────────────────────────────────────────────

static uint32_t avg_color(const cv::Mat& block) {
    cv::Scalar mean = cv::mean(block);
    uint8_t b = static_cast<uint8_t>(std::clamp(mean[0], 0.0, 255.0));
    uint8_t g = static_cast<uint8_t>(std::clamp(mean[1], 0.0, 255.0));
    uint8_t r = static_cast<uint8_t>(std::clamp(mean[2], 0.0, 255.0));
    return Primitive::pack_rgba(r, g, b);
}

static float brightness(uint32_t rgba) {
    float r = ((rgba >> 24) & 0xFF) / 255.0f;
    float g = ((rgba >> 16) & 0xFF) / 255.0f;
    float b = ((rgba >> 8)  & 0xFF) / 255.0f;
    return 0.299f * r + 0.587f * g + 0.114f * b;
}

// ── Per-style primitive emitters ────────────────────────────────

void Compositor::emit_mosaic(const cv::Mat& block, int bx, int by, int bs,
                              float sx, float sy,
                              std::vector<Primitive>& out) const {
    Primitive p;
    p.type = PrimitiveType::Rect;
    p.x = bx * sx;
    p.y = by * sy;
    p.width  = bs * sx;
    p.height = bs * sy;
    p.rgba = avg_color(block);
    p.filled = true;
    out.push_back(p);
}

void Compositor::emit_stipple(const cv::Mat& block, int bx, int by, int bs,
                               float sx, float sy,
                               std::vector<Primitive>& out) const {
    uint32_t color = avg_color(block);
    float br = brightness(color);

    // More dots for darker areas
    int n_dots = static_cast<int>((1.0f - br) * 4) + 1;
    float half = bs * 0.5f;

    for (int i = 0; i < n_dots; ++i) {
        Primitive p;
        p.type = PrimitiveType::Dot;
        // Distribute dots within block
        float off_x = (i % 2) * half;
        float off_y = (i / 2) * half;
        p.x = (bx + off_x + half * 0.5f) * sx;
        p.y = (by + off_y + half * 0.5f) * sy;
        p.size = std::max(1.0f, (1.0f - br) * bs * 0.4f * sx);
        p.rgba = color;
        p.filled = true;
        out.push_back(p);
    }
}

void Compositor::emit_voronoi(const cv::Mat& block, int bx, int by, int bs,
                               float sx, float sy,
                               std::vector<Primitive>& out) const {
    // Voronoi cell approximated as a path/polygon
    Primitive p;
    p.type = PrimitiveType::Rect;
    p.x = bx * sx;
    p.y = by * sy;
    p.width  = bs * sx;
    p.height = bs * sy;
    p.rgba = avg_color(block);
    p.filled = true;
    out.push_back(p);
}

void Compositor::emit_ascii(const cv::Mat& block, int bx, int by, int bs,
                             float sx, float sy,
                             std::vector<Primitive>& out) const {
    uint32_t color = avg_color(block);
    float br = brightness(color);

    // Select glyph based on brightness
    static const char32_t ramp[] = U" .:-=+*#%@";
    int idx = static_cast<int>(br * 9.0f);
    idx = std::clamp(idx, 0, 9);

    Primitive p;
    p.type = PrimitiveType::Glyph;
    p.x = bx * sx;
    p.y = by * sy;
    p.size = bs * std::min(sx, sy);
    p.rgba = color;
    p.codepoint = ramp[idx];
    out.push_back(p);
}

void Compositor::emit_hatching(const cv::Mat& block, int bx, int by, int bs,
                                float sx, float sy,
                                std::vector<Primitive>& out) const {
    uint32_t color = avg_color(block);
    float br = brightness(color);

    // Fewer lines for brighter areas
    int n_lines = static_cast<int>((1.0f - br) * 3) + 1;
    float step = static_cast<float>(bs) / (n_lines + 1);

    for (int i = 0; i < n_lines; ++i) {
        float offset = step * (i + 1);
        Primitive p;
        p.type = PrimitiveType::Line;
        p.x  = bx * sx;
        p.y  = (by + offset) * sy;
        p.x2 = (bx + bs) * sx;
        p.y2 = (by + offset) * sy;
        p.thickness = std::max(0.5f, (1.0f - br) * 2.0f);
        p.rgba = color;
        out.push_back(p);
    }
}

void Compositor::emit_contour(const cv::Mat& block, int bx, int by, int /*bs*/,
                               float sx, float sy,
                               std::vector<Primitive>& out) const {
    // Convert block to grayscale and detect edges
    cv::Mat gray;
    cv::cvtColor(block, gray, cv::COLOR_BGR2GRAY);

    cv::Mat edges;
    cv::Canny(gray, edges, 50, 150);

    uint32_t color = avg_color(block);

    // Emit line primitives for edge pixels
    for (int y = 0; y < edges.rows - 1; ++y) {
        for (int x = 0; x < edges.cols - 1; ++x) {
            if (edges.at<uint8_t>(y, x) > 0) {
                Primitive p;
                p.type = PrimitiveType::Line;
                p.x  = (bx + x) * sx;
                p.y  = (by + y) * sy;
                p.x2 = (bx + x + 1) * sx;
                p.y2 = (by + y + 1) * sy;
                p.thickness = 1.0f;
                p.rgba = color;
                out.push_back(p);
            }
        }
    }
}

void Compositor::emit_block(StyleId style, const cv::Mat& block,
                             int bx, int by, int bs,
                             float sx, float sy,
                             std::vector<Primitive>& out) const {
    switch (style) {
        case StyleId::Ascii:    emit_ascii(block, bx, by, bs, sx, sy, out); break;
        case StyleId::Mosaic:   emit_mosaic(block, bx, by, bs, sx, sy, out); break;
        case StyleId::Stipple:  emit_stipple(block, bx, by, bs, sx, sy, out); break;
        case StyleId::Hatching: emit_hatching(block, bx, by, bs, sx, sy, out); break;
        case StyleId::Contour:  emit_contour(block, bx, by, bs, sx, sy, out); break;
        case StyleId::Voronoi:  emit_voronoi(block, bx, by, bs, sx, sy, out); break;
    }
}

// ── Compositor ──────────────────────────────────────────────────

Scene Compositor::compose(
    const cv::Mat& /*source*/,
    const StyleMap& style_map,
    const std::array<cv::Mat, NUM_STYLES>& style_outputs,
    int target_w, int target_h
) const {
    Scene scene;
    scene.width  = target_w;
    scene.height = target_h;
    scene.style_name = "mixed";
    scene.background_color = "#000000";

    // We work in the style_output resolution (typically 128×128)
    int src_h = style_outputs[0].rows;
    int src_w = style_outputs[0].cols;

    float scale_x = static_cast<float>(target_w) / src_w;
    float scale_y = static_cast<float>(target_h) / src_h;

    for (int by = 0; by < src_h; by += BLOCK_SIZE) {
        for (int bx = 0; bx < src_w; bx += BLOCK_SIZE) {
            int bs = std::min(BLOCK_SIZE, std::min(src_h - by, src_w - bx));

            // Determine dominant style for this block center
            int cy = std::min(by + bs / 2, style_map.h - 1);
            int cx = std::min(bx + bs / 2, style_map.w - 1);
            StyleId style = style_map.dominant(cy, cx);

            int sid = static_cast<int>(style);
            cv::Rect roi(bx, by, bs, bs);
            cv::Mat block = style_outputs[sid](roi);

            emit_block(style, block, bx, by, bs, scale_x, scale_y,
                       scene.primitives);
        }
    }

    return scene;
}

Scene Compositor::compose_single(
    const cv::Mat& /*source*/,
    const cv::Mat& style_output,
    StyleId style,
    int target_w, int target_h
) const {
    Scene scene;
    scene.width  = target_w;
    scene.height = target_h;
    scene.style_name = style_id_name(style);
    scene.background_color = "#000000";

    int src_h = style_output.rows;
    int src_w = style_output.cols;

    float scale_x = static_cast<float>(target_w) / src_w;
    float scale_y = static_cast<float>(target_h) / src_h;

    for (int by = 0; by < src_h; by += BLOCK_SIZE) {
        for (int bx = 0; bx < src_w; bx += BLOCK_SIZE) {
            int bs = std::min(BLOCK_SIZE, std::min(src_h - by, src_w - bx));
            cv::Rect roi(bx, by, bs, bs);
            cv::Mat block = style_output(roi);

            emit_block(style, block, bx, by, bs, scale_x, scale_y,
                       scene.primitives);
        }
    }

    return scene;
}

} // namespace lumina
