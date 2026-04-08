#include "lumina/lumina_capi.h"
#include "lumina/analyzer.hpp"
#include "lumina/core.hpp"
#include "lumina/output/svg_writer.hpp"
#include "lumina/style_module.hpp"
#include "lumina/styles/ascii.hpp"
#include "lumina/styles/manga.hpp"

#include <nlohmann/json.hpp>

#include <cstring>
#include <memory>
#include <string>

static char* to_c_string(const std::string& s) {
    char* out = static_cast<char*>(std::malloc(s.size() + 1));
    if (out) {
        std::memcpy(out, s.data(), s.size());
        out[s.size()] = '\0';
    }
    return out;
}

static lumina::StylePtr make_style(const char* name) {
    std::string s = name ? name : "ascii";
    if (s == "ascii")    return std::make_unique<lumina::AsciiStyle>();
    if (s == "manga")    return std::make_unique<lumina::MangaStyle>();
    return nullptr;
}

static lumina::RenderConfig parse_config(const char* json_str) {
    lumina::RenderConfig cfg;
    if (!json_str || json_str[0] == '\0') return cfg;

    auto j = nlohmann::json::parse(json_str, nullptr, false);
    if (j.is_discarded() || !j.is_object()) return cfg;

    if (j.contains("charset"))            cfg.charset            = j["charset"].get<std::string>();
    if (j.contains("min_block_size"))     cfg.min_block_size     = j["min_block_size"].get<int>();
    if (j.contains("variance_threshold")) cfg.variance_threshold = j["variance_threshold"].get<float>();
    if (j.contains("depth_factor"))       cfg.depth_factor       = j["depth_factor"].get<float>();
    if (j.contains("use_original_color")) cfg.use_original_color = j["use_original_color"].get<bool>();
    if (j.contains("use_orientation"))    cfg.use_orientation    = j["use_orientation"].get<bool>();
    if (j.contains("invert_brightness"))  cfg.invert_brightness  = j["invert_brightness"].get<bool>();
    if (j.contains("max_primitives"))     cfg.max_primitives     = j["max_primitives"].get<int>();
    if (j.contains("quality"))            cfg.quality            = j["quality"].get<float>();

    return cfg;
}

extern "C" {

LUMINA_EXPORT const char* lumina_version(void) {
    return "0.2.0";
}

LUMINA_EXPORT char* lumina_list_styles(void) {
    return to_c_string(R"(["ascii","manga"])");
}

LUMINA_EXPORT char* lumina_render_svg(const char* image_path,
                                       const char* style,
                                       const char* config_json) {
    if (!image_path) return nullptr;

    auto style_mod = make_style(style);
    if (!style_mod) return nullptr;

    lumina::ImageAnalyzer analyzer(image_path);
    if (!analyzer.valid()) return nullptr;

    auto maps = analyzer.analyze();
    auto config = parse_config(config_json);
    auto scene = style_mod->generate(maps, config);
    return to_c_string(lumina::SvgWriter::render(scene));
}

LUMINA_EXPORT void lumina_free_string(char* str) {
    std::free(str);
}

} // extern "C"