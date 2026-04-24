// Smoke tests for Vulkan ops: every op must match its CPU reference within tolerance.

#include "lumina/neural/vulkan/context.hpp"
#include "lumina/neural/vulkan/vtensor.hpp"
#include "lumina/neural/vulkan/ops.hpp"
#include "lumina/neural/ops.hpp"
#include "lumina/neural/tensor.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>

using namespace lumina::neural;

namespace {
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> urand(-1.f, 1.f);

    Tensor random_tensor(int c, int h, int w, float scale = 1.f) {
        Tensor t(c, h, w);
        for (auto& v : t.data) v = urand(rng) * scale;
        return t;
    }

    bool close(const Tensor& a, const Tensor& b, float tol, const char* name) {
        if (a.size() != b.size()) { std::printf("%s FAIL: size mismatch\n", name); return false; }
        float mx = 0.f;
        for (int i = 0; i < a.size(); ++i) mx = std::max(mx, std::fabs(a.data[i] - b.data[i]));
        std::printf("%-14s max|Δ| = %.2e %s\n", name, mx, mx < tol ? "PASS" : "FAIL");
        return mx < tol;
    }
}

int main() {
    vk::Context ctx;
    std::printf("Device: %s (%s)\n\n", ctx.device_name().c_str(),
                ctx.is_integrated_gpu() ? "iGPU" : "discrete");

    int ok = 0, total = 0;
    constexpr float TOL = 1e-4f;

    // ── conv1x1 ──────────────────────────────────────────────────
    {
        const int Cin = 8, Cout = 12, H = 32, W = 32;
        Tensor inp = random_tensor(Cin, H, W);
        Conv1x1Weights w;
        w.in_channels = Cin; w.out_channels = Cout;
        w.kernel.resize(Cout * Cin); w.bias.resize(Cout);
        for (auto& v : w.kernel) v = urand(rng) * 0.1f;
        for (auto& v : w.bias)   v = urand(rng) * 0.1f;
        Tensor ref = conv1x1(inp, w);
        vk::VTensor vin(ctx, Cin, H, W, inp.data.data());
        vk::VTensor vout(ctx, Cout, H, W);
        vk::conv1x1(ctx, vin, w, vout);
        ok += close(vout.download(), ref, TOL, "conv1x1"); ++total;
    }
    // ── dwconv3x3 ────────────────────────────────────────────────
    {
        const int C = 16, H = 32, W = 32;
        Tensor inp = random_tensor(C, H, W);
        DWConvWeights w;
        w.channels = C;
        w.kernel.resize(C * 9); w.bias.resize(C);
        for (auto& v : w.kernel) v = urand(rng) * 0.1f;
        for (auto& v : w.bias)   v = urand(rng) * 0.1f;
        Tensor ref = depthwise_conv3x3(inp, w);
        vk::VTensor vin(ctx, C, H, W, inp.data.data());
        vk::VTensor vout(ctx, C, H, W);
        vk::dwconv3x3(ctx, vin, w, vout);
        ok += close(vout.download(), ref, TOL, "dwconv3x3"); ++total;
    }
    // ── batch_norm (in-place) ────────────────────────────────────
    {
        const int C = 8, H = 16, W = 16;
        Tensor inp = random_tensor(C, H, W);
        BNWeights bn;
        bn.channels = C;
        bn.gamma.resize(C); bn.beta.resize(C); bn.mean.resize(C); bn.var.resize(C);
        for (int c = 0; c < C; ++c) {
            bn.gamma[c] = 0.5f + 0.5f * urand(rng);
            bn.beta[c]  = urand(rng) * 0.1f;
            bn.mean[c]  = urand(rng) * 0.1f;
            bn.var[c]   = 0.5f + 0.5f * std::fabs(urand(rng));
        }
        Tensor ref = batch_norm(inp, bn);
        vk::VTensor vio(ctx, C, H, W, inp.data.data());
        vk::batch_norm(ctx, vio, bn);
        ok += close(vio.download(), ref, TOL, "batch_norm"); ++total;
    }
    // ── relu ─────────────────────────────────────────────────────
    {
        const int C = 4, H = 16, W = 16;
        Tensor inp = random_tensor(C, H, W);
        Tensor ref = relu(inp);
        vk::VTensor vio(ctx, C, H, W, inp.data.data());
        vk::relu(ctx, vio);
        ok += close(vio.download(), ref, TOL, "relu"); ++total;
    }
    // ── max_pool2x2 ──────────────────────────────────────────────
    {
        const int C = 6, H = 16, W = 16;
        Tensor inp = random_tensor(C, H, W);
        Tensor ref = max_pool2x2(inp);
        vk::VTensor vin(ctx, C, H, W, inp.data.data());
        vk::VTensor vout(ctx, C, H/2, W/2);
        vk::max_pool2x2(ctx, vin, vout);
        ok += close(vout.download(), ref, TOL, "max_pool2x2"); ++total;
    }
    // ── upsample2x ───────────────────────────────────────────────
    {
        const int C = 4, H = 8, W = 8;
        Tensor inp = random_tensor(C, H, W);
        Tensor ref = upsample2x(inp);
        vk::VTensor vin(ctx, C, H, W, inp.data.data());
        vk::VTensor vout(ctx, C, H*2, W*2);
        vk::upsample2x(ctx, vin, vout);
        ok += close(vout.download(), ref, TOL, "upsample2x"); ++total;
    }
    // ── add ──────────────────────────────────────────────────────
    {
        const int C = 4, H = 16, W = 16;
        Tensor a_t = random_tensor(C, H, W);
        Tensor b_t = random_tensor(C, H, W);
        Tensor ref = add(a_t, b_t);
        vk::VTensor va(ctx, C, H, W, a_t.data.data());
        vk::VTensor vb(ctx, C, H, W, b_t.data.data());
        vk::VTensor vo(ctx, C, H, W);
        vk::add(ctx, va, vb, vo);
        ok += close(vo.download(), ref, TOL, "add"); ++total;
    }

    std::printf("\nResult: %d/%d passed\n", ok, total);
    return ok == total ? 0 : 1;
}
