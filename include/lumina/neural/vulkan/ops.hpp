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

}  // namespace lumina::neural::vk
