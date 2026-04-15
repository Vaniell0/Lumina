#pragma once

#include "ops.hpp"

#include <cstdint>
#include <filesystem>
#include <string>
#include <unordered_map>
#include <vector>

namespace lumina::neural {

// ── .lmw (Lumina Model Weights) binary format ───────────────────
//
// Header:
//   magic:     4 bytes  "LMW\0"
//   version:   uint32   (currently 1)
//   n_layers:  uint32   number of named tensors
//
// Per layer:
//   name_len:  uint32
//   name:      char[name_len]
//   n_dims:    uint32
//   dims:      uint32[n_dims]
//   data:      float32[product(dims)]

constexpr uint32_t LMW_MAGIC   = 0x004D4C57; // "LMW\0" little-endian
constexpr uint32_t LMW_VERSION_1 = 1;
constexpr uint32_t LMW_VERSION_2 = 2;

struct WeightTensor {
    std::string name;
    std::vector<uint32_t> shape;
    std::vector<float> data;

    uint32_t numel() const;
};

// All named weight tensors from a .lmw file
struct WeightFile {
    uint32_t version = 0;
    std::unordered_map<std::string, std::string> metadata;
    std::unordered_map<std::string, WeightTensor> tensors;

    // Load from disk; throws on error. Supports v1 and v2 formats.
    static WeightFile load(const std::filesystem::path& path);

    // Get metadata value with default
    std::string meta(const std::string& key, const std::string& def = "") const {
        auto it = metadata.find(key);
        return it != metadata.end() ? it->second : def;
    }

    int meta_int(const std::string& key, int def = 0) const {
        auto it = metadata.find(key);
        return it != metadata.end() ? std::stoi(it->second) : def;
    }

    bool meta_bool(const std::string& key, bool def = false) const {
        auto it = metadata.find(key);
        return it != metadata.end() ? (it->second == "1") : def;
    }

    // Extract ConvWeights for a named conv layer prefix (e.g. "enc1.conv1")
    // expects: prefix.weight (out_ch, in_ch, 3, 3) and prefix.bias (out_ch)
    ConvWeights get_conv(const std::string& prefix) const;

    // Extract Conv1x1Weights
    Conv1x1Weights get_conv1x1(const std::string& prefix) const;

    // Extract DWConvWeights for a depthwise conv layer
    // expects: prefix.weight (channels, 1, 3, 3) and prefix.bias (channels)
    DWConvWeights get_dwconv(const std::string& prefix) const;

    // Extract FCWeights for a fully-connected layer
    // expects: prefix.weight (out, in) and prefix.bias (out)
    FCWeights get_fc(const std::string& prefix) const;

    // Extract BNWeights for a named BN layer prefix
    // expects: prefix.weight, prefix.bias, prefix.running_mean, prefix.running_var
    BNWeights get_bn(const std::string& prefix) const;

    // Check if a tensor exists
    bool has(const std::string& name) const {
        return tensors.count(name) > 0;
    }
};

} // namespace lumina::neural
