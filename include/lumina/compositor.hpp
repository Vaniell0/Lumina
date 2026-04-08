#pragma once

#include "core.hpp"
#include "neural/tensor.hpp"

#include <array>
#include <opencv2/core.hpp>
#include <string>
#include <vector>

namespace lumina {

// Style indices matching the segmenter output channels
enum class StyleId : int {
    Ascii    = 0,
    Mosaic   = 1,
    Stipple  = 2,
    Hatching = 3,
    Contour  = 4,
    Voronoi  = 5,
};

constexpr int NUM_STYLES = 6;

inline const char* style_id_name(StyleId id) {
    constexpr const char* names[] = {
        "ascii", "mosaic", "stipple", "hatching", "contour", "voronoi"
    };
    return names[static_cast<int>(id)];
}

inline StyleId style_id_from_name(const std::string& name) {
    if (name == "ascii")    return StyleId::Ascii;
    if (name == "mosaic")   return StyleId::Mosaic;
    if (name == "stipple")  return StyleId::Stipple;
    if (name == "hatching") return StyleId::Hatching;
    if (name == "contour")  return StyleId::Contour;
    if (name == "voronoi")  return StyleId::Voronoi;
    return StyleId::Mosaic; // fallback
}

// Per-pixel style assignment from segmenter
struct StyleMap {
    int h, w;
    // style_probs[style_id][y * w + x] = probability
    std::array<std::vector<float>, NUM_STYLES> style_probs;

    // Get dominant style at pixel
    StyleId dominant(int y, int x) const;

    // Build from segmenter output tensor (6×H×W)
    static StyleMap from_tensor(const neural::Tensor& t);
};

// Assembles style model outputs into a Scene of primitives
class Compositor {
public:
    // Compose from multiple style outputs using a style map
    Scene compose(
        const cv::Mat& source,                          // original image (for color reference)
        const StyleMap& style_map,                      // segmenter output
        const std::array<cv::Mat, NUM_STYLES>& style_outputs,  // model outputs (128×128 RGB)
        int target_w, int target_h
    ) const;

    // Compose from a single style output (SingleStyle mode)
    Scene compose_single(
        const cv::Mat& source,
        const cv::Mat& style_output,
        StyleId style,
        int target_w, int target_h
    ) const;

private:
    // Block size for primitive generation
    static constexpr int BLOCK_SIZE = 4;

    void emit_mosaic(const cv::Mat& block, int bx, int by, int bs,
                     float scale_x, float scale_y,
                     std::vector<Primitive>& out) const;

    void emit_stipple(const cv::Mat& block, int bx, int by, int bs,
                      float scale_x, float scale_y,
                      std::vector<Primitive>& out) const;

    void emit_voronoi(const cv::Mat& block, int bx, int by, int bs,
                      float scale_x, float scale_y,
                      std::vector<Primitive>& out) const;

    void emit_ascii(const cv::Mat& block, int bx, int by, int bs,
                    float scale_x, float scale_y,
                    std::vector<Primitive>& out) const;

    void emit_hatching(const cv::Mat& block, int bx, int by, int bs,
                       float scale_x, float scale_y,
                       std::vector<Primitive>& out) const;

    void emit_contour(const cv::Mat& block, int bx, int by, int bs,
                      float scale_x, float scale_y,
                      std::vector<Primitive>& out) const;

    void emit_block(StyleId style, const cv::Mat& block,
                    int bx, int by, int bs,
                    float scale_x, float scale_y,
                    std::vector<Primitive>& out) const;
};

} // namespace lumina
