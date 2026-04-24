#include "lumina/neural/vulkan/conv2d.hpp"
#include "lumina/neural/vulkan/context.hpp"

#include <kompute/Kompute.hpp>

#include <cstdint>
#include <stdexcept>

namespace lumina::neural::vk {

namespace {
    // Cache SPIR-V for conv2d shader.
    const std::vector<uint32_t>& conv2d_spirv() {
        static const std::vector<uint32_t> code = load_spirv("conv2d");
        return code;
    }

    struct Conv2dPush {
        int32_t Cin;
        int32_t Cout;
        int32_t H;
        int32_t W;
    };
}  // namespace

void conv3x3(Context& ctx,
             const VTensor&     in,
             const ConvWeights& w,
             VTensor&           out) {
    if (in.c() != w.in_channels || out.c() != w.out_channels) {
        throw std::invalid_argument("conv3x3: channel mismatch");
    }
    if (in.h() != out.h() || in.w() != out.w()) {
        throw std::invalid_argument("conv3x3: spatial shape mismatch (stride=1 pad=1 expected)");
    }
    if (w.kernel.size() != static_cast<std::size_t>(w.out_channels * w.in_channels * 9) ||
        w.bias.size()   != static_cast<std::size_t>(w.out_channels)) {
        throw std::invalid_argument("conv3x3: weight buffer sizes inconsistent");
    }

    auto& mgr = ctx.manager();

    auto ker_t  = mgr.tensor(w.kernel);
    auto bias_t = mgr.tensor(w.bias);

    std::vector<std::shared_ptr<kp::Tensor>> bindings = {
        std::static_pointer_cast<kp::Tensor>(const_cast<VTensor&>(in).raw()),
        std::static_pointer_cast<kp::Tensor>(ker_t),
        std::static_pointer_cast<kp::Tensor>(bias_t),
        std::static_pointer_cast<kp::Tensor>(out.raw()),
    };

    // Workgroup size (matches local_size in shader).
    constexpr uint32_t WG_X = 16, WG_Y = 16;
    const uint32_t gx = (static_cast<uint32_t>(in.w()) + WG_X - 1) / WG_X;
    const uint32_t gy = (static_cast<uint32_t>(in.h()) + WG_Y - 1) / WG_Y;
    const uint32_t gz = static_cast<uint32_t>(w.out_channels);
    const kp::Workgroup wg = { gx, gy, gz };

    Conv2dPush push { w.in_channels, w.out_channels, in.h(), in.w() };
    std::vector<int32_t> push_v = { push.Cin, push.Cout, push.H, push.W };

    auto algo = mgr.algorithm<float, int32_t>(
        bindings,
        conv2d_spirv(),
        wg,
        /*spec_constants*/ {},
        push_v);

    mgr.sequence()
        ->record<kp::OpTensorSyncDevice>({ker_t, bias_t})
        ->record<kp::OpAlgoDispatch>(algo)
        ->eval();
}

}  // namespace lumina::neural::vk
