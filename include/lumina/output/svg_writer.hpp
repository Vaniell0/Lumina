#pragma once

#include "../core.hpp"

#include <filesystem>
#include <string>

namespace lumina {

class SvgWriter {
public:
    // Render scene to SVG string
    static std::string render(const Scene& scene);

    // Save scene to SVG file
    static void save(const Scene& scene, const std::filesystem::path& path);

private:
    static std::string escape_xml(const std::string& s);
    static std::string color_attr(uint32_t rgba);
    static void render_glyph(const Primitive& p, std::string& out);
    static void render_dot(const Primitive& p, std::string& out);
    static void render_line(const Primitive& p, std::string& out);
    static void render_triangle(const Primitive& p, std::string& out);
    static void render_circle(const Primitive& p, std::string& out);
    static void render_ellipse(const Primitive& p, std::string& out);
    static void render_rect(const Primitive& p, std::string& out);
    static void render_bezier(const Primitive& p, std::string& out);
    static void render_stroke(const Primitive& p, std::string& out);
    static void render_path(const Primitive& p, std::string& out);
};

} // namespace lumina
