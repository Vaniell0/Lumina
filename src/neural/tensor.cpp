#include "lumina/neural/tensor.hpp"

#include <opencv2/imgproc.hpp>

namespace lumina::neural {

Tensor::Tensor(int c, int h, int w)
    : c(c), h(h), w(w), data(c * h * w, 0.0f) {}

Tensor::Tensor(int c, int h, int w, float fill)
    : c(c), h(h), w(w), data(c * h * w, fill) {}

Tensor Tensor::from_cv(const cv::Mat& img) {
    cv::Mat rgb;
    if (img.channels() == 1) {
        cv::cvtColor(img, rgb, cv::COLOR_GRAY2RGB);
    } else {
        cv::cvtColor(img, rgb, cv::COLOR_BGR2RGB);
    }

    cv::Mat float_img;
    rgb.convertTo(float_img, CV_32FC3, 1.0 / 255.0);

    Tensor t(3, float_img.rows, float_img.cols);

    for (int y = 0; y < t.h; ++y) {
        const auto* row = float_img.ptr<cv::Vec3f>(y);
        for (int x = 0; x < t.w; ++x) {
            t.at(0, y, x) = row[x][0]; // R
            t.at(1, y, x) = row[x][1]; // G
            t.at(2, y, x) = row[x][2]; // B
        }
    }

    return t;
}

cv::Mat Tensor::to_cv() const {
    assert(c == 3 || c == 1);

    if (c == 1) {
        cv::Mat gray(h, w, CV_8UC1);
        for (int y = 0; y < h; ++y) {
            auto* row = gray.ptr<uint8_t>(y);
            for (int x = 0; x < w; ++x) {
                float v = std::clamp(at(0, y, x), 0.0f, 1.0f);
                row[x] = static_cast<uint8_t>(v * 255.0f + 0.5f);
            }
        }
        return gray;
    }

    cv::Mat bgr(h, w, CV_8UC3);
    for (int y = 0; y < h; ++y) {
        auto* row = bgr.ptr<cv::Vec3b>(y);
        for (int x = 0; x < w; ++x) {
            float r = std::clamp(at(0, y, x), 0.0f, 1.0f);
            float g = std::clamp(at(1, y, x), 0.0f, 1.0f);
            float b = std::clamp(at(2, y, x), 0.0f, 1.0f);
            row[x][0] = static_cast<uint8_t>(b * 255.0f + 0.5f); // B
            row[x][1] = static_cast<uint8_t>(g * 255.0f + 0.5f); // G
            row[x][2] = static_cast<uint8_t>(r * 255.0f + 0.5f); // R
        }
    }

    return bgr;
}

} // namespace lumina::neural
