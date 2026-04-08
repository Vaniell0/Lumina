#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace lumina {

// ── Primitive types ─────────────────────────────────────────────

enum class PrimitiveType {
    Glyph,      // Single character (ASCII/Unicode/Braille)
    Dot,        // Filled circle (stippling)
    Line,       // Line segment (hatching, string art)
    Triangle,   // Filled triangle (low-poly, geometric)
    Circle,     // Filled/stroked circle
    Ellipse,    // Filled/stroked ellipse
    Rect,       // Rectangle
    Bezier,     // Cubic bezier curve
    Stroke,     // Multi-point brush stroke (Hertzmann)
    Path,       // SVG path string (for complex shapes)
};

struct Primitive {
    PrimitiveType type = PrimitiveType::Glyph;

    // Position (top-left or center depending on type)
    float x = 0.0f;
    float y = 0.0f;

    // Dimensions
    float size = 1.0f;
    float width = 0.0f;
    float height = 0.0f;

    // Color: R(24-31) G(16-23) B(8-15) A(0-7)
    uint32_t rgba = 0xFFFFFFFF;

    // Glyph-specific
    char32_t codepoint = U' ';

    // Line/Stroke specific
    float x2 = 0.0f;
    float y2 = 0.0f;
    float thickness = 1.0f;

    // Multi-point data (Triangle vertices, Bezier control points, Stroke path)
    std::vector<float> points;

    // SVG path data string (for Path type: "M10,20 L30,40 Z")
    std::string path_data;

    // Orientation angle (radians)
    float orientation = 0.0f;

    // Fill vs stroke
    bool filled = true;

    // ── Color helpers ───────────────────────────────────────────

    static uint32_t pack_rgba(uint8_t r, uint8_t g, uint8_t b, uint8_t a = 255) {
        return (static_cast<uint32_t>(r) << 24) |
               (static_cast<uint32_t>(g) << 16) |
               (static_cast<uint32_t>(b) << 8)  |
               static_cast<uint32_t>(a);
    }

    uint8_t r() const { return (rgba >> 24) & 0xFF; }
    uint8_t g() const { return (rgba >> 16) & 0xFF; }
    uint8_t b() const { return (rgba >> 8)  & 0xFF; }
    uint8_t a() const { return  rgba        & 0xFF; }
};

// ── Scene ───────────────────────────────────────────────────────

struct Scene {
    int width  = 0;
    int height = 0;
    std::string style_name;
    std::vector<Primitive> primitives;
    std::string background_color = "#000000";
};

// ── Render config ───────────────────────────────────────────────

struct RenderConfig {
    // Quadtree
    int   min_block_size      = 4;
    float variance_threshold  = 10.0f;
    float depth_factor        = 2.2f;
    bool  fixed_grid          = false; // true = no quadtree, fixed block_size grid

    // ASCII style
    std::string charset       = "extended";  // "basic", "extended", "braille", "blocks"
    bool use_original_color   = true;
    bool use_orientation      = true;

    // Brightness
    bool invert_brightness    = false; // true = light-background mode

    // Pixel art
    bool  dither              = false; // Bayer 4x4 ordered dithering

    // Manga style
    float ink_thickness       = 2.5f;  // Base ink outline thickness

    // General
    int   max_primitives      = 0;  // 0 = unlimited
    float quality             = 1.0f;  // 1.0 = max quality, lower = faster
};

} // namespace lumina
