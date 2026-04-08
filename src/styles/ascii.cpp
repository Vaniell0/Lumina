#include "lumina/styles/ascii.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>

namespace lumina {

// ── Glyph palettes ──────────────────────────────────────────────

// Basic: 10 levels, brightness only
static const char32_t BASIC_RAMP[] = {
    U'@', U'#', U'%', U'&', U'$', U'*', U'o', U'+', U'=', U'-',
    U':', U'.', U' '
};
static constexpr int BASIC_RAMP_SIZE = 13;

// Extended: 30+ levels including directional and structural
static const char32_t EXTENDED_DENSE[]  = { U'@', U'#', U'%', U'&', U'W', U'M', U'B', U'N' };
static const char32_t EXTENDED_MEDIUM[] = { U'$', U'X', U'0', U'O', U'8', U'Q', U'D', U'Z' };
static const char32_t EXTENDED_LIGHT[]  = { U'*', U'+', U'=', U'~', U'^', U':', U';', U',' };
static const char32_t EXTENDED_SPARSE[] = { U'.', U'\'', U'`', U' ' };

// Directional glyphs (selected by orientation angle)
static const char32_t DIR_HORIZONTAL = U'\u2500'; // ─
static const char32_t DIR_VERTICAL   = U'\u2502'; // │
static const char32_t DIR_DIAG_FWD   = U'/';
static const char32_t DIR_DIAG_BACK  = U'\\';

// Block elements (Unicode)
static const char32_t BLOCKS[] = {
    U'\u2588', // █ Full block
    U'\u2593', // ▓ Dark shade
    U'\u2592', // ▒ Medium shade
    U'\u2591', // ░ Light shade
    U' '
};
static constexpr int BLOCKS_SIZE = 5;

// Braille (each character is a 2x4 dot matrix = 8 bits)
// U+2800 to U+28FF, 256 combinations
static constexpr char32_t BRAILLE_BASE = U'\u2800';

// ── Implementation ──────────────────────────────────────────────

char32_t AsciiStyle::select_glyph(uint8_t brightness, float orientation,
                                   uint8_t edge_strength,
                                   const std::string& charset) const {
    if (charset == "blocks") {
        int idx = (brightness * (BLOCKS_SIZE - 1)) / 255;
        // Invert: dark = full block
        return BLOCKS[BLOCKS_SIZE - 1 - idx];
    }

    if (charset == "braille") {
        // Map 8 brightness sub-regions to braille dots
        // For single-block braille, use brightness threshold
        int level = std::clamp(static_cast<int>(brightness) * 8 / 256, 0, 7);
        // Braille dots: progressively fill from 0 to 8 dots
        static const uint8_t braille_levels[] = {
            0xFF, // all dots on (darkest)
            0xFE, 0xF6, 0xE4, 0xC0, 0x80, 0x40, 0x00
        };
        return BRAILLE_BASE + braille_levels[level];
    }

    // Extended charset with orientation awareness
    // NOTE: mapping is inverted — bright pixels get dense glyphs (visible on dark bg)
    if (charset == "extended") {
        // Very dark → skip (background shows through)
        if (brightness < 15) return U' ';

        // Use directional glyph on strong edges
        if (edge_strength > 100) {
            float angle = std::fmod(orientation, std::numbers::pi_v<float>);
            if (angle < 0) angle += std::numbers::pi_v<float>;

            float deg = angle * 180.0f / std::numbers::pi_v<float>;

            if (deg < 22.5f || deg >= 157.5f)  return DIR_HORIZONTAL;
            if (deg >= 22.5f && deg < 67.5f)    return DIR_DIAG_FWD;
            if (deg >= 67.5f && deg < 112.5f)   return DIR_VERTICAL;
            if (deg >= 112.5f && deg < 157.5f)  return DIR_DIAG_BACK;
        }

        // Inverted: bright → dense, dim → sparse
        uint8_t inv = 255 - brightness;
        if (inv < 32)       return EXTENDED_SPARSE[std::min(3, inv * 4 / 32)];
        else if (inv < 100) return EXTENDED_LIGHT[(inv - 32) * 8 / 68];
        else if (inv < 180) return EXTENDED_MEDIUM[(inv - 100) * 8 / 80];
        else                return EXTENDED_DENSE[std::min(7, (inv - 180) * 8 / 76)];
    }

    // Basic: simple brightness ramp
    int idx = (brightness * (BASIC_RAMP_SIZE - 1)) / 255;
    return BASIC_RAMP[BASIC_RAMP_SIZE - 1 - idx];
}

uint32_t AsciiStyle::sample_block_color(const cv::Mat& source,
                                         int x, int y, int w, int h) {
    // Clamp ROI to image bounds
    int x2 = std::min(x + w, source.cols);
    int y2 = std::min(y + h, source.rows);
    if (x >= source.cols || y >= source.rows || x2 <= x || y2 <= y) {
        return Primitive::pack_rgba(128, 128, 128);
    }

    cv::Rect roi(x, y, x2 - x, y2 - y);
    cv::Scalar mean = cv::mean(source(roi));

    // OpenCV BGR → our RGB
    return Primitive::pack_rgba(
        static_cast<uint8_t>(mean[2]),  // R
        static_cast<uint8_t>(mean[1]),  // G
        static_cast<uint8_t>(mean[0])   // B
    );
}

void AsciiStyle::process_block(const AnalysisMaps& maps,
                                const RenderConfig& config,
                                int x, int y, int size,
                                Scene& scene) {
    int w = std::min(size, maps.grayscale.cols - x);
    int h = std::min(size, maps.grayscale.rows - y);
    if (w <= 0 || h <= 0) return;

    cv::Rect roi(x, y, w, h);
    cv::Mat block = maps.grayscale(roi);

    cv::Scalar mean_val, stddev_val;
    cv::meanStdDev(block, mean_val, stddev_val);

    // Recurse if variance is high and block is large enough
    if (stddev_val[0] > config.variance_threshold && size > config.min_block_size) {
        int half = size / 2;
        process_block(maps, config, x, y, half, scene);
        process_block(maps, config, x + half, y, half, scene);
        process_block(maps, config, x, y + half, half, scene);
        process_block(maps, config, x + half, y + half, half, scene);
        return;
    }

    uint8_t avg_bright = static_cast<uint8_t>(mean_val[0]);

    // Skip very dark blocks — background represents them
    if (avg_bright < 10) return;

    // Sample orientation at block center
    int cy = std::min(y + h / 2, maps.orientation.rows - 1);
    int cx = std::min(x + w / 2, maps.orientation.cols - 1);
    float angle = maps.orientation.at<float>(cy, cx);

    // Sample edge strength
    uint8_t edge_str = maps.edges.at<uint8_t>(cy, cx);

    // Select glyph
    char32_t ch = select_glyph(avg_bright, angle, edge_str, config.charset);

    // Color from original image or synthetic
    uint32_t color;
    if (config.use_original_color) {
        color = sample_block_color(maps.source, x, y, w, h);
    } else {
        // Synthetic cyan-tinted (original Lumina look)
        uint8_t r = avg_bright;
        uint8_t g = static_cast<uint8_t>(avg_bright * 0.95f);
        uint8_t b = static_cast<uint8_t>(std::min(255.0f, avg_bright * 1.05f));
        color = Primitive::pack_rgba(r, g, b);
    }

    // Depth/vignette
    float center_x = maps.grayscale.cols / 2.0f;
    float center_y = maps.grayscale.rows / 2.0f;
    float dist = std::hypot(x + w / 2.0f - center_x, y + h / 2.0f - center_y)
                 / std::max(center_x, center_y);
    float depth = std::clamp(1.0f - dist * config.depth_factor, 0.3f, 1.0f);

    // Apply depth to color
    uint8_t cr = static_cast<uint8_t>(((color >> 24) & 0xFF) * depth);
    uint8_t cg = static_cast<uint8_t>(((color >> 16) & 0xFF) * depth);
    uint8_t cb = static_cast<uint8_t>(((color >> 8)  & 0xFF) * depth);

    // Boost dim colors for visibility on dark backgrounds
    float lum = 0.299f * cr + 0.587f * cg + 0.114f * cb;
    if (lum > 5.0f && lum < 180.0f) {
        float boost = std::min(180.0f / lum, 5.0f);
        cr = static_cast<uint8_t>(std::min(255.0f, cr * boost));
        cg = static_cast<uint8_t>(std::min(255.0f, cg * boost));
        cb = static_cast<uint8_t>(std::min(255.0f, cb * boost));
    }

    // Skip characters too dark to see
    int max_channel = std::max({cr, cg, cb});
    if (max_channel < 25) return;

    color = Primitive::pack_rgba(cr, cg, cb);

    // Compress font size range: original [min_block..32] has ~8x ratio
    // Squeeze to ~3x ratio so large/small glyphs are closer in size
    float min_sz = static_cast<float>(config.min_block_size);
    float font_size = min_sz + (size - min_sz) * 0.35f;

    Primitive p;
    p.type = PrimitiveType::Glyph;
    p.x = static_cast<float>(x);
    p.y = static_cast<float>(y);
    p.size = font_size;
    p.rgba = color;
    p.codepoint = ch;
    p.orientation = config.use_orientation ? angle : 0.0f;

    scene.primitives.push_back(std::move(p));
}

Scene AsciiStyle::generate(const AnalysisMaps& maps,
                            const RenderConfig& config) {
    Scene scene;
    scene.width = maps.grayscale.cols;
    scene.height = maps.grayscale.rows;
    scene.style_name = "ascii";
    scene.background_color = "transparent";

    // fixed_grid: no quadtree, just iterate min_block_size cells
    int start_size = config.fixed_grid ? config.min_block_size : 32;
    for (int y = 0; y < maps.grayscale.rows; y += start_size) {
        for (int x = 0; x < maps.grayscale.cols; x += start_size) {
            process_block(maps, config, x, y, start_size, scene);
        }
    }

    return scene;
}

} // namespace lumina
