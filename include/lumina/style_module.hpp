#pragma once

#include "core.hpp"
#include "analyzer.hpp"

#include <memory>
#include <string>

namespace lumina {

class StyleModule {
public:
    virtual ~StyleModule() = default;

    // Human-readable name (e.g. "ascii", "stipple", "dither")
    virtual std::string name() const = 0;

    // Generate primitives from analysis maps
    virtual Scene generate(const AnalysisMaps& maps,
                           const RenderConfig& config) = 0;
};

using StylePtr = std::unique_ptr<StyleModule>;

} // namespace lumina
