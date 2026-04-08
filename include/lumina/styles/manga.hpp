#pragma once

#include "../style_module.hpp"

#include <vector>

namespace lumina {

class MangaStyle : public StyleModule {
public:
    std::string name() const override { return "manga"; }
    Scene generate(const AnalysisMaps& maps, const RenderConfig& config) override;

    // Color helper (reuses PixelArtStyle::Color pattern)
    struct Color {
        uint8_t r, g, b;

        uint32_t to_rgba() const { return Primitive::pack_rgba(r, g, b); }

        int distance_sq(const Color& o) const {
            int dr = static_cast<int>(r) - o.r;
            int dg = static_cast<int>(g) - o.g;
            int db = static_cast<int>(b) - o.b;
            return dr * dr + dg * dg + db * db;
        }
    };

private:
    // Layer 1: Flat color base (Rect) — cel-shading regions
    void generate_flat_base(const AnalysisMaps& maps, const RenderConfig& config,
                            Scene& scene);

    // Layer 2: Screentone dots (Dot) — halftone pattern
    void generate_screentone(const AnalysisMaps& maps, const RenderConfig& config,
                             Scene& scene);

    // Layer 3: Shadow hatching (Line) — cross-hatching in dark areas
    void generate_shadow_hatching(const AnalysisMaps& maps, const RenderConfig& config,
                                  Scene& scene);

    // Layer 4: Cel-shade boundaries (Line) — thin structural lines
    void generate_cel_boundaries(const AnalysisMaps& maps, const RenderConfig& config,
                                 Scene& scene);

    // Layer 5: Ink outlines (Stroke + Bezier) — XDoG brush strokes
    void generate_ink_outlines(const AnalysisMaps& maps, const RenderConfig& config,
                               Scene& scene);

    // Median-cut palette extraction
    std::vector<Color> extract_palette(const cv::Mat& source, int n_colors) const;
    int nearest_palette(const Color& c, const std::vector<Color>& palette) const;
};

} // namespace lumina
