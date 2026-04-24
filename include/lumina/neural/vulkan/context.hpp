#pragma once

#include <memory>
#include <string>
#include <vector>

namespace kp { class Manager; }

namespace lumina::neural::vk {

class Context {
public:
    explicit Context(uint32_t device_index = 0);
    ~Context();

    Context(const Context&)            = delete;
    Context& operator=(const Context&) = delete;

    kp::Manager& manager() { return *mgr_; }

    std::string device_name() const { return device_name_; }
    bool        is_integrated_gpu() const { return integrated_; }

private:
    std::unique_ptr<kp::Manager> mgr_;
    std::string                  device_name_;
    bool                         integrated_ = false;
};

std::vector<uint32_t> load_spirv(const std::string& name);

}  // namespace lumina::neural::vk
