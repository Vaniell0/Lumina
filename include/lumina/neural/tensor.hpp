#pragma once

#include <vector>
#include <cassert>
#include <cmath>
#include <algorithm>
#include <opencv2/core.hpp>

namespace lumina::neural {

// 3D tensor with CHW (Channels, Height, Width) layout, float32
struct Tensor {
    int c = 0;  // channels
    int h = 0;  // height
    int w = 0;  // width
    std::vector<float> data;

    Tensor() = default;
    Tensor(int c, int h, int w);
    Tensor(int c, int h, int w, float fill);

    int size() const { return c * h * w; }
    bool empty() const { return data.empty(); }

    float& at(int ch, int y, int x) {
        assert(ch >= 0 && ch < c && y >= 0 && y < h && x >= 0 && x < w);
        return data[(ch * h + y) * w + x];
    }

    float at(int ch, int y, int x) const {
        assert(ch >= 0 && ch < c && y >= 0 && y < h && x >= 0 && x < w);
        return data[(ch * h + y) * w + x];
    }

    // Pointer to start of channel
    float* channel_ptr(int ch) {
        return data.data() + ch * h * w;
    }

    const float* channel_ptr(int ch) const {
        return data.data() + ch * h * w;
    }

    // Convert OpenCV BGR Mat (uint8) to RGB float [0,1] tensor
    static Tensor from_cv(const cv::Mat& img);

    // Convert RGB float tensor to BGR uint8 Mat
    cv::Mat to_cv() const;
};

} // namespace lumina::neural
