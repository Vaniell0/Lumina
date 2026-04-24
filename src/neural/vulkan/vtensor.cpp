#include "lumina/neural/vulkan/vtensor.hpp"
#include "lumina/neural/vulkan/context.hpp"

#include <kompute/Kompute.hpp>

#include <cstring>
#include <stdexcept>

namespace lumina::neural::vk {

VTensor::VTensor(Context& ctx, int c, int h, int w, const float* init)
    : c_(c), h_(h), w_(w), ctx_(&ctx) {
    if (c <= 0 || h <= 0 || w <= 0) {
        throw std::invalid_argument("VTensor: non-positive shape");
    }
    std::vector<float> buf(static_cast<std::size_t>(size()), 0.0f);
    if (init) std::memcpy(buf.data(), init, buf.size() * sizeof(float));
    tensor_ = ctx.manager().tensor(buf);
    ctx.manager().sequence()
        ->record<kp::OpTensorSyncDevice>({tensor_})
        ->eval();
}

VTensor::~VTensor() = default;

VTensor::VTensor(VTensor&& o) noexcept
    : c_(o.c_), h_(o.h_), w_(o.w_),
      tensor_(std::move(o.tensor_)), ctx_(o.ctx_) {
    o.c_ = o.h_ = o.w_ = 0;
    o.ctx_ = nullptr;
}

VTensor& VTensor::operator=(VTensor&& o) noexcept {
    if (this != &o) {
        c_ = o.c_; h_ = o.h_; w_ = o.w_;
        tensor_ = std::move(o.tensor_);
        ctx_ = o.ctx_;
        o.c_ = o.h_ = o.w_ = 0;
        o.ctx_ = nullptr;
    }
    return *this;
}

void VTensor::upload(const float* data) {
    std::memcpy(tensor_->data(), data,
                static_cast<std::size_t>(size()) * sizeof(float));
    ctx_->manager().sequence()
        ->record<kp::OpTensorSyncDevice>({tensor_})
        ->eval();
}

void VTensor::upload(const Tensor& host) {
    if (host.c != c_ || host.h != h_ || host.w != w_) {
        throw std::invalid_argument("VTensor::upload: shape mismatch");
    }
    upload(host.data.data());
}

void VTensor::download(float* out) const {
    ctx_->manager().sequence()
        ->record<kp::OpTensorSyncLocal>({tensor_})
        ->eval();
    std::memcpy(out, tensor_->data(),
                static_cast<std::size_t>(size()) * sizeof(float));
}

Tensor VTensor::download() const {
    Tensor t(c_, h_, w_);
    download(t.data.data());
    return t;
}

std::vector<float> VTensor::download_vec() const {
    std::vector<float> v(size());
    download(v.data());
    return v;
}

}  // namespace lumina::neural::vk
