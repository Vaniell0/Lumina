#pragma once

#include "lumina/neural/vulkan/vtensor.hpp"
#include "lumina/neural/ops.hpp"

namespace lumina::neural::vk {

class Context;

// Pointwise 1x1 conv: out (Cout, H, W) = in (Cin, H, W) * W + b.
void conv1x1(Context& ctx, const VTensor& in, const Conv1x1Weights& w, VTensor& out);

// Depthwise 3x3 conv, stride=1, padding=1. Each input channel gets its own kernel.
void dwconv3x3(Context& ctx, const VTensor& in, const DWConvWeights& w, VTensor& out);

// BatchNorm inference in-place: io = gamma*(io-mean)/sqrt(var+eps) + beta.
void batch_norm(Context& ctx, VTensor& io, const BNWeights& w);

// ReLU in-place: io = max(io, 0).
void relu(Context& ctx, VTensor& io);

// MaxPool 2x2 stride=2: out (C, H/2, W/2).
void max_pool2x2(Context& ctx, const VTensor& in, VTensor& out);

// Nearest upsample 2x: out (C, 2H, 2W).
void upsample2x(Context& ctx, const VTensor& in, VTensor& out);

// Element-wise add: out = a + b.
void add(Context& ctx, const VTensor& a, const VTensor& b, VTensor& out);

// Element-wise multiply: out = a * b.
void multiply(Context& ctx, const VTensor& a, const VTensor& b, VTensor& out);

// Sigmoid / tanh in-place.
void sigmoid(Context& ctx, VTensor& io);
void tanh_op(Context& ctx, VTensor& io);

// Per-channel scale (SE gate apply): out[c,y,x] = in[c,y,x] * gate[c]. `gate`
// is a 1-D VTensor with shape (C, 1, 1).
void scale_channel(Context& ctx, const VTensor& in, const VTensor& gate, VTensor& out);

// Global average pool: (C, H, W) -> (C, 1, 1).
void global_avg_pool(Context& ctx, const VTensor& in, VTensor& out);

// Fully-connected on a 1-D vector (B=1): out (N_out) = W · x + b.
void linear(Context& ctx, const VTensor& x, const FCWeights& w, VTensor& out);

// GroupNorm in-place on (C, H, W). `aff` holds gamma(C) followed by beta(C).
void group_norm(Context& ctx, VTensor& io, int groups,
                const std::vector<float>& gamma,
                const std::vector<float>& beta,
                float eps = 1e-5f);

// Preprocess RGB (3,H,W) -> 6ch (3 RGB + Sobel + Laplacian + LocalContrast).
// Host must provide normalization scalars computed ahead of time (see CPU
// `lumina::neural::MangaNetV5::preprocess_input` for how they are derived).
void preprocess_6ch(Context& ctx, const VTensor& rgb_3ch, VTensor& out_6ch,
                    float sobel_max, float lap_max,
                    float lc_min,   float lc_max);

}  // namespace lumina::neural::vk
