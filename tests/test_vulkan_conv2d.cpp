// Smoke test: Vulkan conv3x3 must match the CPU reference within numerical tolerance.
// Builds only when LUMINA_WITH_VULKAN is enabled.

#include "lumina/neural/vulkan/context.hpp"
#include "lumina/neural/vulkan/vtensor.hpp"
#include "lumina/neural/vulkan/conv2d.hpp"
#include "lumina/neural/ops.hpp"
#include "lumina/neural/tensor.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>

int main() {
    using namespace lumina::neural;

    constexpr int Cin = 3, Cout = 8, H = 64, W = 64;
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.f, 1.f);

    Tensor inp(Cin, H, W);
    for (auto& v : inp.data) v = dist(rng);

    ConvWeights w;
    w.in_channels  = Cin;
    w.out_channels = Cout;
    w.kernel.resize(Cout * Cin * 9);
    w.bias.resize(Cout);
    for (auto& v : w.kernel) v = dist(rng) * 0.1f;
    for (auto& v : w.bias)   v = dist(rng) * 0.1f;

    // ── CPU reference (existing conv2d op — already a 3x3 kernel) ──
    Tensor ref = lumina::neural::conv2d(inp, w);

    // ── Vulkan path ────────────────────────────────────────────────
    vk::Context ctx;
    std::printf("Vulkan device: %s (%s GPU)\n",
                ctx.device_name().c_str(),
                ctx.is_integrated_gpu() ? "integrated" : "discrete/other");

    vk::VTensor vin (ctx, Cin, H, W, inp.data.data());
    vk::VTensor vout(ctx, Cout, H, W);

    using clk = std::chrono::high_resolution_clock;
    auto t0 = clk::now();
    vk::conv3x3(ctx, vin, w, vout);
    Tensor got = vout.download();
    auto t1 = clk::now();
    double ms_first = std::chrono::duration<double, std::milli>(t1 - t0).count();

    // Warm steady-state timing.
    constexpr int N_BENCH = 50;
    auto tb0 = clk::now();
    for (int i = 0; i < N_BENCH; ++i) vk::conv3x3(ctx, vin, w, vout);
    auto tb1 = clk::now();
    double ms_steady = std::chrono::duration<double, std::milli>(tb1 - tb0).count() / N_BENCH;

    // ── Compare ────────────────────────────────────────────────────
    float max_abs = 0.f, max_rel = 0.f;
    for (int i = 0; i < ref.size(); ++i) {
        float d = std::fabs(ref.data[i] - got.data[i]);
        max_abs = std::max(max_abs, d);
        float r = d / (std::fabs(ref.data[i]) + 1e-6f);
        max_rel = std::max(max_rel, r);
    }

    std::printf("Shape: in (%d,%d,%d) → out (%d,%d,%d)\n", Cin, H, W, Cout, H, W);
    std::printf("Vulkan conv3x3: first %.3f ms (incl pipeline build), steady %.3f ms/iter (avg of %d)\n",
                ms_first, ms_steady, N_BENCH);
    std::printf("Max |cpu-gpu|  = %.2e   Max rel err = %.2e\n", max_abs, max_rel);

    const float tol = 1e-4f;
    if (max_abs > tol) {
        std::fprintf(stderr, "FAIL: max abs diff %.2e exceeds tolerance %.2e\n", max_abs, tol);
        return 1;
    }
    std::puts("PASS");
    return 0;
}
