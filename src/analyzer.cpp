#include "lumina/analyzer.hpp"

#include <spdlog/spdlog.h>

namespace lumina {

ImageAnalyzer::ImageAnalyzer(const std::filesystem::path& path) {
    m_source = cv::imread(path.string(), cv::IMREAD_COLOR);
    if (m_source.empty()) {
        spdlog::error("Failed to load image: {}", path.string());
    }
}

bool ImageAnalyzer::valid() const {
    return !m_source.empty();
}

int ImageAnalyzer::width() const {
    return m_source.cols;
}

int ImageAnalyzer::height() const {
    return m_source.rows;
}

AnalysisMaps ImageAnalyzer::analyze() const {
    AnalysisMaps maps;

    if (m_source.empty()) return maps;

    // Keep original for color sampling
    maps.source = m_source.clone();

    // Grayscale
    cv::cvtColor(m_source, maps.grayscale, cv::COLOR_BGR2GRAY);

    // CIE LAB for perceptual color matching
    cv::cvtColor(m_source, maps.color_lab, cv::COLOR_BGR2Lab);

    // Sobel gradients
    cv::Mat grad_x, grad_y;
    cv::Sobel(maps.grayscale, grad_x, CV_32F, 1, 0, 3);
    cv::Sobel(maps.grayscale, grad_y, CV_32F, 0, 1, 3);

    // Polar: magnitude + orientation
    cv::cartToPolar(grad_x, grad_y, maps.edges, maps.orientation);

    // Threshold weak edges
    cv::threshold(maps.edges, maps.edges, 80, 255, cv::THRESH_TOZERO);
    maps.edges.convertTo(maps.edges, CV_8U);

    return maps;
}

} // namespace lumina
