#include "lumina/neural/vulkan/context.hpp"

#include <kompute/Kompute.hpp>

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>

#ifndef LUMINA_SHADER_DIR
#error "LUMINA_SHADER_DIR not defined; CMake must set it to the SPIR-V output directory"
#endif

namespace lumina::neural::vk {

Context::Context(uint32_t device_index) {
    // Pick a GPU device. Prefer integrated (Iris Xe) if caller passes index 0 and first is integrated.
    auto mgr  = std::make_unique<kp::Manager>(device_index);
    auto devs = mgr->listDevices();
    if (device_index < devs.size()) {
        auto props   = devs[device_index].getProperties();
        device_name_ = std::string(props.deviceName.data());
        integrated_  = props.deviceType == ::vk::PhysicalDeviceType::eIntegratedGpu;
    }
    mgr_ = std::move(mgr);
}

Context::~Context() = default;

std::vector<uint32_t> load_spirv(const std::string& name) {
    std::filesystem::path path = std::filesystem::path(LUMINA_SHADER_DIR) / (name + ".spv");
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("SPIR-V not found: " + path.string());
    const std::size_t bytes = f.tellg();
    if (bytes % 4 != 0) throw std::runtime_error("SPIR-V size not multiple of 4: " + path.string());
    std::vector<uint32_t> words(bytes / 4);
    f.seekg(0);
    f.read(reinterpret_cast<char*>(words.data()), bytes);
    return words;
}

}  // namespace lumina::neural::vk
