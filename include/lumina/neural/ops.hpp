#pragma once

#include "tensor.hpp"

#include <vector>

namespace lumina::neural {

// ── Weight structures (stateless — weights passed as parameters) ──

struct ConvWeights {
    int in_channels;
    int out_channels;
    // kernel 3x3: weights[out_ch][in_ch][ky][kx] flattened
    std::vector<float> kernel;  // size: out_channels * in_channels * 9
    std::vector<float> bias;    // size: out_channels
};

struct Conv1x1Weights {
    int in_channels;
    int out_channels;
    std::vector<float> kernel;  // size: out_channels * in_channels
    std::vector<float> bias;    // size: out_channels
};

// Depthwise conv 3x3: each channel convolved with its own 3x3 kernel
struct DWConvWeights {
    int channels;
    std::vector<float> kernel;  // size: channels * 9
    std::vector<float> bias;    // size: channels
};

// Fully-connected layer (for SE block)
struct FCWeights {
    int in_features;
    int out_features;
    std::vector<float> weight;  // size: out_features * in_features
    std::vector<float> bias;    // size: out_features
};

struct BNWeights {
    int channels;
    std::vector<float> gamma;    // scale
    std::vector<float> beta;     // shift
    std::vector<float> mean;     // running mean
    std::vector<float> var;      // running variance
    float epsilon = 1e-5f;
};

// ── Operations ───────────────────────────────────────────────────

// 3x3 convolution with pad=1, stride=1
Tensor conv2d(const Tensor& input, const ConvWeights& w);

// 1x1 pointwise convolution
Tensor conv1x1(const Tensor& input, const Conv1x1Weights& w);

// Depthwise 3x3 convolution with pad=1, stride=1
Tensor depthwise_conv3x3(const Tensor& input, const DWConvWeights& w);

// Depthwise 3x3 convolution with dilation (pad=dilation, stride=1)
Tensor depthwise_conv3x3_dilated(const Tensor& input, const DWConvWeights& w, int dilation);

// Activation functions
Tensor relu(const Tensor& x);
Tensor sigmoid(const Tensor& x);
Tensor tanh(const Tensor& x);

// Batch normalization (inference mode)
Tensor batch_norm(const Tensor& x, const BNWeights& w);

// 2x2 max pooling, stride 2
Tensor max_pool2x2(const Tensor& x);

// 2x nearest-neighbor upsampling
Tensor upsample2x(const Tensor& x);

// Concatenate along channel axis (skip connections)
Tensor concat_channels(const Tensor& a, const Tensor& b);

// Element-wise addition (residual connections)
Tensor add(const Tensor& a, const Tensor& b);

// Element-wise multiplication (SFT modulation, line/tone compositing)
Tensor multiply(const Tensor& a, const Tensor& b);

// a + s * b (compositing: (1 - line) * tone)
Tensor scale_add(const Tensor& a, float s, const Tensor& b);

// Expand 1-channel tensor to n channels (grayscale → RGB)
Tensor expand_channels(const Tensor& x, int n);

// Global average pooling → Tensor(C, 1, 1)
Tensor global_avg_pool(const Tensor& x);

// Fully-connected layer: x(C,1,1) → (out,1,1)
Tensor fc(const Tensor& x, const FCWeights& w);

} // namespace lumina::neural
