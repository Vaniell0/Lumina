#pragma once

#include <filesystem>
#include <opencv2/opencv.hpp>

namespace lumina {

struct AnalysisMaps {
    cv::Mat source;       // Original BGR image
    cv::Mat grayscale;    // Grayscale
    cv::Mat edges;        // Edge magnitude (Sobel)
    cv::Mat orientation;  // Gradient orientation (radians)
    cv::Mat color_lab;    // CIE LAB color space (for perceptual matching)
};

class ImageAnalyzer {
public:
    explicit ImageAnalyzer(const std::filesystem::path& path);

    // Returns false if image failed to load
    bool valid() const;

    // Run full analysis pipeline
    AnalysisMaps analyze() const;

    // Image dimensions
    int width() const;
    int height() const;

private:
    cv::Mat m_source;
};

} // namespace lumina
