#include "lumina/neural/vulkan/ops.hpp"
#include "lumina/neural/vulkan/context.hpp"

#include <kompute/Kompute.hpp>

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <unordered_map>

namespace lumina::neural::vk {

namespace {
    const std::vector<uint32_t>& spirv(const std::string& name) {
        // Cached per-name SPIR-V blob.
        static std::unordered_map<std::string, std::vector<uint32_t>> cache;
        auto it = cache.find(name);
        if (it == cache.end()) {
            it = cache.emplace(name, load_spirv(name)).first;
        }
        return it->second;
    }

    kp::Workgroup wg3d(int W, int H, int Z,
                       uint32_t wx = 16, uint32_t wy = 16) {
        return { (uint32_t(W) + wx - 1) / wx,
                 (uint32_t(H) + wy - 1) / wy,
                 uint32_t(Z) };
    }

    kp::Workgroup wg1d(int N, uint32_t wx = 256) {
        return { (uint32_t(N) + wx - 1) / wx, 1u, 1u };
    }
}

// ── conv1x1 ──────────────────────────────────────────────────────
void conv1x1(Context& ctx, const VTensor& in, const Conv1x1Weights& w, VTensor& out) {
    if (in.c() != w.in_channels || out.c() != w.out_channels ||
        in.h() != out.h() || in.w() != out.w()) {
        throw std::invalid_argument("conv1x1: shape mismatch");
    }
    auto& mgr = ctx.manager();
    auto ker = mgr.tensor(w.kernel);
    auto bias = mgr.tensor(w.bias);
    std::vector<std::shared_ptr<kp::Tensor>> binds = {
        std::static_pointer_cast<kp::Tensor>(const_cast<VTensor&>(in).raw()),
        std::static_pointer_cast<kp::Tensor>(ker),
        std::static_pointer_cast<kp::Tensor>(bias),
        std::static_pointer_cast<kp::Tensor>(out.raw()),
    };
    std::vector<int32_t> push = { w.in_channels, w.out_channels, in.h(), in.w() };
    auto algo = mgr.algorithm<float, int32_t>(
        binds, spirv("conv1x1"),
        wg3d(in.w(), in.h(), w.out_channels), {}, push);
    mgr.sequence()
        ->record<kp::OpTensorSyncDevice>({ker, bias})
        ->record<kp::OpAlgoDispatch>(algo)
        ->eval();
}

// ── depthwise 3x3 ────────────────────────────────────────────────
void dwconv3x3(Context& ctx, const VTensor& in, const DWConvWeights& w, VTensor& out) {
    if (in.c() != w.channels || out.c() != w.channels ||
        in.h() != out.h() || in.w() != out.w()) {
        throw std::invalid_argument("dwconv3x3: shape mismatch");
    }
    auto& mgr = ctx.manager();
    auto ker = mgr.tensor(w.kernel);
    auto bias = mgr.tensor(w.bias);
    std::vector<std::shared_ptr<kp::Tensor>> binds = {
        std::static_pointer_cast<kp::Tensor>(const_cast<VTensor&>(in).raw()),
        std::static_pointer_cast<kp::Tensor>(ker),
        std::static_pointer_cast<kp::Tensor>(bias),
        std::static_pointer_cast<kp::Tensor>(out.raw()),
    };
    std::vector<int32_t> push = { w.channels, in.h(), in.w() };
    auto algo = mgr.algorithm<float, int32_t>(
        binds, spirv("dwconv3x3"),
        wg3d(in.w(), in.h(), w.channels), {}, push);
    mgr.sequence()
        ->record<kp::OpTensorSyncDevice>({ker, bias})
        ->record<kp::OpAlgoDispatch>(algo)
        ->eval();
}

// ── batch_norm (in-place) ────────────────────────────────────────
void batch_norm(Context& ctx, VTensor& io, const BNWeights& w) {
    if (io.c() != w.channels) throw std::invalid_argument("batch_norm: channel mismatch");
    auto& mgr = ctx.manager();
    std::vector<float> par(static_cast<std::size_t>(4 * w.channels));
    for (int c = 0; c < w.channels; ++c) {
        par[0 * w.channels + c] = w.gamma[c];
        par[1 * w.channels + c] = w.beta[c];
        par[2 * w.channels + c] = w.mean[c];
        par[3 * w.channels + c] = w.var[c];
    }
    auto par_t = mgr.tensor(par);
    std::vector<std::shared_ptr<kp::Tensor>> binds = {
        std::static_pointer_cast<kp::Tensor>(io.raw()),
        std::static_pointer_cast<kp::Tensor>(par_t),
    };
    struct Push { int32_t C, H, W; float eps; } push { w.channels, io.h(), io.w(), w.epsilon };
    std::vector<int32_t> push_i = { push.C, push.H, push.W };
    std::vector<float>   push_f = { push.eps };
    // Kompute doesn't mix i32+f32 in push; pack as two algorithms' specialization
    // consts alternative: re-declare push as 4 floats — simpler.
    std::vector<float> push_all = {
        static_cast<float>(push.C),
        static_cast<float>(push.H),
        static_cast<float>(push.W),
        push.eps,
    };
    // Our shader declares (int,int,int,float); use reinterpret-as-int32 for first three.
    std::vector<int32_t> push_ints(4);
    push_ints[0] = push.C; push_ints[1] = push.H; push_ints[2] = push.W;
    std::memcpy(&push_ints[3], &push.eps, sizeof(float));
    auto algo = mgr.algorithm<float, int32_t>(
        binds, spirv("batchnorm"),
        wg3d(io.w(), io.h(), w.channels), {}, push_ints);
    mgr.sequence()
        ->record<kp::OpTensorSyncDevice>({par_t})
        ->record<kp::OpAlgoDispatch>(algo)
        ->eval();
}

// ── relu (in-place) ──────────────────────────────────────────────
void relu(Context& ctx, VTensor& io) {
    auto& mgr = ctx.manager();
    std::vector<std::shared_ptr<kp::Tensor>> binds = {
        std::static_pointer_cast<kp::Tensor>(io.raw()),
    };
    std::vector<int32_t> push = { io.size() };
    auto algo = mgr.algorithm<float, int32_t>(
        binds, spirv("relu"), wg1d(io.size()), {}, push);
    mgr.sequence()->record<kp::OpAlgoDispatch>(algo)->eval();
}

// ── max_pool 2x2 ─────────────────────────────────────────────────
void max_pool2x2(Context& ctx, const VTensor& in, VTensor& out) {
    if (out.c() != in.c() || out.h() != in.h() / 2 || out.w() != in.w() / 2) {
        throw std::invalid_argument("max_pool2x2: output must be (C, H/2, W/2)");
    }
    auto& mgr = ctx.manager();
    std::vector<std::shared_ptr<kp::Tensor>> binds = {
        std::static_pointer_cast<kp::Tensor>(const_cast<VTensor&>(in).raw()),
        std::static_pointer_cast<kp::Tensor>(out.raw()),
    };
    std::vector<int32_t> push = { in.c(), in.h(), in.w() };
    auto algo = mgr.algorithm<float, int32_t>(
        binds, spirv("maxpool2x2"),
        wg3d(out.w(), out.h(), in.c()), {}, push);
    mgr.sequence()->record<kp::OpAlgoDispatch>(algo)->eval();
}

// ── upsample 2x nearest ──────────────────────────────────────────
void upsample2x(Context& ctx, const VTensor& in, VTensor& out) {
    if (out.c() != in.c() || out.h() != in.h() * 2 || out.w() != in.w() * 2) {
        throw std::invalid_argument("upsample2x: output must be (C, 2H, 2W)");
    }
    auto& mgr = ctx.manager();
    std::vector<std::shared_ptr<kp::Tensor>> binds = {
        std::static_pointer_cast<kp::Tensor>(const_cast<VTensor&>(in).raw()),
        std::static_pointer_cast<kp::Tensor>(out.raw()),
    };
    std::vector<int32_t> push = { in.c(), in.h(), in.w() };
    auto algo = mgr.algorithm<float, int32_t>(
        binds, spirv("upsample2x"),
        wg3d(out.w(), out.h(), in.c()), {}, push);
    mgr.sequence()->record<kp::OpAlgoDispatch>(algo)->eval();
}

// ── elementwise add ──────────────────────────────────────────────
void add(Context& ctx, const VTensor& a, const VTensor& b, VTensor& out) {
    if (a.size() != b.size() || a.size() != out.size()) {
        throw std::invalid_argument("add: size mismatch");
    }
    auto& mgr = ctx.manager();
    std::vector<std::shared_ptr<kp::Tensor>> binds = {
        std::static_pointer_cast<kp::Tensor>(const_cast<VTensor&>(a).raw()),
        std::static_pointer_cast<kp::Tensor>(const_cast<VTensor&>(b).raw()),
        std::static_pointer_cast<kp::Tensor>(out.raw()),
    };
    std::vector<int32_t> push = { a.size() };
    auto algo = mgr.algorithm<float, int32_t>(
        binds, spirv("add"), wg1d(a.size()), {}, push);
    mgr.sequence()->record<kp::OpAlgoDispatch>(algo)->eval();
}

// ── elementwise multiply ────────────────────────────────────────
void multiply(Context& ctx, const VTensor& a, const VTensor& b, VTensor& out) {
    if (a.size() != b.size() || a.size() != out.size()) {
        throw std::invalid_argument("multiply: size mismatch");
    }
    auto& mgr = ctx.manager();
    std::vector<std::shared_ptr<kp::Tensor>> binds = {
        std::static_pointer_cast<kp::Tensor>(const_cast<VTensor&>(a).raw()),
        std::static_pointer_cast<kp::Tensor>(const_cast<VTensor&>(b).raw()),
        std::static_pointer_cast<kp::Tensor>(out.raw()),
    };
    std::vector<int32_t> push = { a.size() };
    auto algo = mgr.algorithm<float, int32_t>(
        binds, spirv("multiply"), wg1d(a.size()), {}, push);
    mgr.sequence()->record<kp::OpAlgoDispatch>(algo)->eval();
}

// ── sigmoid / tanh (in-place) ───────────────────────────────────
static void _unary_inplace(Context& ctx, VTensor& io, const char* name) {
    auto& mgr = ctx.manager();
    std::vector<std::shared_ptr<kp::Tensor>> binds = {
        std::static_pointer_cast<kp::Tensor>(io.raw()),
    };
    std::vector<int32_t> push = { io.size() };
    auto algo = mgr.algorithm<float, int32_t>(
        binds, spirv(name), wg1d(io.size()), {}, push);
    mgr.sequence()->record<kp::OpAlgoDispatch>(algo)->eval();
}

void sigmoid(Context& ctx, VTensor& io)  { _unary_inplace(ctx, io, "sigmoid"); }
void tanh_op(Context& ctx, VTensor& io)  { _unary_inplace(ctx, io, "tanh");    }

// ── per-channel scale (SE gate) ─────────────────────────────────
void scale_channel(Context& ctx, const VTensor& in, const VTensor& gate, VTensor& out) {
    if (in.c() != gate.size() || in.c() != out.c() ||
        in.h() != out.h() || in.w() != out.w()) {
        throw std::invalid_argument("scale_channel: shape mismatch");
    }
    auto& mgr = ctx.manager();
    std::vector<std::shared_ptr<kp::Tensor>> binds = {
        std::static_pointer_cast<kp::Tensor>(const_cast<VTensor&>(in).raw()),
        std::static_pointer_cast<kp::Tensor>(const_cast<VTensor&>(gate).raw()),
        std::static_pointer_cast<kp::Tensor>(out.raw()),
    };
    std::vector<int32_t> push = { in.c(), in.h(), in.w() };
    auto algo = mgr.algorithm<float, int32_t>(
        binds, spirv("scale_channel"),
        wg3d(in.w(), in.h(), in.c()), {}, push);
    mgr.sequence()->record<kp::OpAlgoDispatch>(algo)->eval();
}

// ── global avg pool ─────────────────────────────────────────────
void global_avg_pool(Context& ctx, const VTensor& in, VTensor& out) {
    if (in.c() != out.size() || out.h() != 1 || out.w() != 1) {
        throw std::invalid_argument("global_avg_pool: output must be (C, 1, 1)");
    }
    auto& mgr = ctx.manager();
    std::vector<std::shared_ptr<kp::Tensor>> binds = {
        std::static_pointer_cast<kp::Tensor>(const_cast<VTensor&>(in).raw()),
        std::static_pointer_cast<kp::Tensor>(out.raw()),
    };
    std::vector<int32_t> push = { in.c(), in.h(), in.w() };
    // workgroup: z = ceil(C / 32)
    auto wg = kp::Workgroup{ 1u, 1u, (uint32_t(in.c()) + 31) / 32 };
    auto algo = mgr.algorithm<float, int32_t>(
        binds, spirv("global_avg_pool"), wg, {}, push);
    mgr.sequence()->record<kp::OpAlgoDispatch>(algo)->eval();
}

// ── linear (fully-connected) ────────────────────────────────────
void linear(Context& ctx, const VTensor& x, const FCWeights& w, VTensor& out) {
    if (x.size() != w.in_features || out.size() != w.out_features) {
        throw std::invalid_argument("linear: dimension mismatch");
    }
    auto& mgr = ctx.manager();
    auto W_t = mgr.tensor(w.weight);
    auto b_t = mgr.tensor(w.bias);
    std::vector<std::shared_ptr<kp::Tensor>> binds = {
        std::static_pointer_cast<kp::Tensor>(const_cast<VTensor&>(x).raw()),
        std::static_pointer_cast<kp::Tensor>(W_t),
        std::static_pointer_cast<kp::Tensor>(b_t),
        std::static_pointer_cast<kp::Tensor>(out.raw()),
    };
    std::vector<int32_t> push = { w.in_features, w.out_features };
    auto wg = kp::Workgroup{ (uint32_t(w.out_features) + 63) / 64, 1u, 1u };
    auto algo = mgr.algorithm<float, int32_t>(
        binds, spirv("linear"), wg, {}, push);
    mgr.sequence()
        ->record<kp::OpTensorSyncDevice>({W_t, b_t})
        ->record<kp::OpAlgoDispatch>(algo)
        ->eval();
}

// ── group_norm ──────────────────────────────────────────────────
void group_norm(Context& ctx, VTensor& io, int groups,
                const std::vector<float>& gamma,
                const std::vector<float>& beta,
                float eps) {
    if (io.c() % groups != 0) {
        throw std::invalid_argument("group_norm: C must be divisible by groups");
    }
    if (static_cast<int>(gamma.size()) != io.c() || static_cast<int>(beta.size()) != io.c()) {
        throw std::invalid_argument("group_norm: gamma/beta length mismatch");
    }
    auto& mgr = ctx.manager();
    std::vector<float> aff(static_cast<std::size_t>(2 * io.c()));
    for (int c = 0; c < io.c(); ++c) {
        aff[0 * io.c() + c] = gamma[c];
        aff[1 * io.c() + c] = beta[c];
    }
    auto aff_t = mgr.tensor(aff);
    std::vector<std::shared_ptr<kp::Tensor>> binds = {
        std::static_pointer_cast<kp::Tensor>(io.raw()),
        std::static_pointer_cast<kp::Tensor>(aff_t),
    };
    std::vector<int32_t> push(5);
    push[0] = io.c(); push[1] = io.h(); push[2] = io.w(); push[3] = groups;
    std::memcpy(&push[4], &eps, sizeof(float));
    auto wg = kp::Workgroup{ 1u, 1u, uint32_t(groups) };
    auto algo = mgr.algorithm<float, int32_t>(
        binds, spirv("group_norm"), wg, {}, push);
    mgr.sequence()
        ->record<kp::OpTensorSyncDevice>({aff_t})
        ->record<kp::OpAlgoDispatch>(algo)
        ->eval();
}

// ── preprocess (RGB → 6ch) ──────────────────────────────────────
void preprocess_6ch(Context& ctx, const VTensor& rgb, VTensor& out6,
                    float sobel_max, float lap_max,
                    float lc_min,    float lc_max) {
    if (rgb.c() != 3 || out6.c() != 6 || rgb.h() != out6.h() || rgb.w() != out6.w()) {
        throw std::invalid_argument("preprocess_6ch: need 3ch in and 6ch out of same H,W");
    }
    auto& mgr = ctx.manager();
    std::vector<std::shared_ptr<kp::Tensor>> binds = {
        std::static_pointer_cast<kp::Tensor>(const_cast<VTensor&>(rgb).raw()),
        std::static_pointer_cast<kp::Tensor>(out6.raw()),
    };
    std::vector<int32_t> push(6);
    push[0] = rgb.h(); push[1] = rgb.w();
    std::memcpy(&push[2], &sobel_max, sizeof(float));
    std::memcpy(&push[3], &lap_max,   sizeof(float));
    std::memcpy(&push[4], &lc_min,    sizeof(float));
    std::memcpy(&push[5], &lc_max,    sizeof(float));
    auto algo = mgr.algorithm<float, int32_t>(
        binds, spirv("preprocess_6ch"),
        wg3d(rgb.w(), rgb.h(), 1), {}, push);
    mgr.sequence()->record<kp::OpAlgoDispatch>(algo)->eval();
}

}  // namespace lumina::neural::vk
