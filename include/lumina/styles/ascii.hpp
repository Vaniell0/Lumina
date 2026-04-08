#pragma once

#include "../style_module.hpp"

namespace lumina {

class AsciiStyle : public StyleModule {
public:
    std::string name() const override { return "ascii"; }

    Scene generate(const AnalysisMaps& maps,
                   const RenderConfig& config) override;

private:
    void process_block(const AnalysisMaps& maps,
                       const RenderConfig& config,
                       int x, int y, int size,
                       Scene& scene);

    // Glyph selection based on brightness + orientation + edge strength
    char32_t select_glyph(uint8_t brightness, float orientation,
                          uint8_t edge_strength,
                          const std::string& charset) const;

    // Sample average color from original image for a block
    static uint32_t sample_block_color(const cv::Mat& source,
                                       int x, int y, int w, int h);
};

} // namespace lumina
