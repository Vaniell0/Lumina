#pragma once

#include "lumina/neural/vulkan/vtensor.hpp"
#include "lumina/neural/ops.hpp"

namespace lumina::neural::vk {

class Context;

// Execute a 3x3 conv (stride 1, padding 1) on GPU.
// `in`  (Cin, H, W) → `out` (Cout, H, W)
// Weights must match `ConvWeights` semantics on CPU side.
void conv3x3(Context& ctx,
             const VTensor&     in,
             const ConvWeights& w,
             VTensor&           out);

}  // namespace lumina::neural::vk
