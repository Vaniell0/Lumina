#pragma once

#include "lumina/neural/tensor.hpp"

#include <memory>
#include <vector>

namespace kp {
    class Tensor;
    template <typename T> class TensorT;
}

namespace lumina::neural::vk {

class Context;

// Vulkan device-side float tensor. Storage order matches CHW like the CPU Tensor.
class VTensor {
public:
    VTensor(Context& ctx, int c, int h, int w, const float* init = nullptr);
    ~VTensor();

    VTensor(const VTensor&)            = delete;
    VTensor& operator=(const VTensor&) = delete;

    VTensor(VTensor&&) noexcept;
    VTensor& operator=(VTensor&&) noexcept;

    int c() const { return c_; }
    int h() const { return h_; }
    int w() const { return w_; }
    int size() const { return c_ * h_ * w_; }

    // Upload host buffer → device. `data` must point to size() floats.
    void upload(const float* data);
    void upload(const Tensor& host);

    // Readback device → host.
    void           download(float* out) const;
    Tensor         download() const;
    std::vector<float> download_vec() const;

    // Access the underlying Kompute tensor (for use as shader bind).
    std::shared_ptr<kp::TensorT<float>>&       raw()       { return tensor_; }
    const std::shared_ptr<kp::TensorT<float>>& raw() const { return tensor_; }

private:
    int                                 c_ = 0;
    int                                 h_ = 0;
    int                                 w_ = 0;
    std::shared_ptr<kp::TensorT<float>> tensor_;
    Context*                            ctx_ = nullptr;
};

}  // namespace lumina::neural::vk
