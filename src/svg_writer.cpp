#include "lumina/output/svg_writer.hpp"

#include <cmath>
#include <fmt/core.h>
#include <fstream>

namespace lumina {

std::string SvgWriter::escape_xml(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        switch (c) {
            case '<':  out += "&lt;";  break;
            case '>':  out += "&gt;";  break;
            case '&':  out += "&amp;"; break;
            case '"':  out += "&quot;"; break;
            case '\'': out += "&apos;"; break;
            default:   out += c;        break;
        }
    }
    return out;
}

std::string SvgWriter::color_attr(uint32_t rgba) {
    uint8_t r = (rgba >> 24) & 0xFF;
    uint8_t g = (rgba >> 16) & 0xFF;
    uint8_t b = (rgba >> 8)  & 0xFF;
    return fmt::format("rgb({},{},{})", r, g, b);
}

void SvgWriter::render_glyph(const Primitive& p, std::string& out) {
    if (p.codepoint == U' ') return;

    // Convert codepoint to UTF-8
    std::string utf8;
    char32_t cp = p.codepoint;
    if (cp < 0x80) {
        utf8 += static_cast<char>(cp);
    } else if (cp < 0x800) {
        utf8 += static_cast<char>(0xC0 | (cp >> 6));
        utf8 += static_cast<char>(0x80 | (cp & 0x3F));
    } else if (cp < 0x10000) {
        utf8 += static_cast<char>(0xE0 | (cp >> 12));
        utf8 += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
        utf8 += static_cast<char>(0x80 | (cp & 0x3F));
    } else {
        utf8 += static_cast<char>(0xF0 | (cp >> 18));
        utf8 += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
        utf8 += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
        utf8 += static_cast<char>(0x80 | (cp & 0x3F));
    }

    auto escaped = escape_xml(utf8);
    float y_offset = p.size * 0.8f;

    if (std::abs(p.orientation) > 0.01f) {
        float cx = p.x + p.size * 0.3f;
        float cy = p.y + y_offset * 0.5f;
        float deg = p.orientation * 180.0f / 3.14159265f;
        out += fmt::format(
            "<text x='{:.1f}' y='{:.1f}' font-family='monospace' font-size='{:.1f}' "
            "fill='{}' transform='rotate({:.1f},{:.1f},{:.1f})'>{}</text>\n",
            p.x, p.y + y_offset, p.size, color_attr(p.rgba),
            deg, cx, cy, escaped);
    } else {
        out += fmt::format(
            "<text x='{:.1f}' y='{:.1f}' font-family='monospace' font-size='{:.1f}' "
            "fill='{}'>{}</text>\n",
            p.x, p.y + y_offset, p.size, color_attr(p.rgba), escaped);
    }
}

void SvgWriter::render_dot(const Primitive& p, std::string& out) {
    float r = p.size / 2.0f;
    out += fmt::format(
        "<circle cx='{:.1f}' cy='{:.1f}' r='{:.2f}' fill='{}'/>\n",
        p.x, p.y, r, color_attr(p.rgba));
}

void SvgWriter::render_line(const Primitive& p, std::string& out) {
    out += fmt::format(
        "<line x1='{:.1f}' y1='{:.1f}' x2='{:.1f}' y2='{:.1f}' "
        "stroke='{}' stroke-width='{:.2f}' stroke-linecap='round'/>\n",
        p.x, p.y, p.x2, p.y2, color_attr(p.rgba), p.thickness);
}

void SvgWriter::render_triangle(const Primitive& p, std::string& out) {
    if (p.points.size() < 6) return;
    out += fmt::format(
        "<polygon points='{:.1f},{:.1f} {:.1f},{:.1f} {:.1f},{:.1f}' fill='{}'/>\n",
        p.points[0], p.points[1], p.points[2], p.points[3],
        p.points[4], p.points[5], color_attr(p.rgba));
}

void SvgWriter::render_circle(const Primitive& p, std::string& out) {
    float r = p.size / 2.0f;
    if (p.filled) {
        out += fmt::format(
            "<circle cx='{:.1f}' cy='{:.1f}' r='{:.2f}' fill='{}'/>\n",
            p.x, p.y, r, color_attr(p.rgba));
    } else {
        out += fmt::format(
            "<circle cx='{:.1f}' cy='{:.1f}' r='{:.2f}' fill='none' "
            "stroke='{}' stroke-width='{:.2f}'/>\n",
            p.x, p.y, r, color_attr(p.rgba), p.thickness);
    }
}

void SvgWriter::render_ellipse(const Primitive& p, std::string& out) {
    float rx = p.width / 2.0f;
    float ry = p.height / 2.0f;
    out += fmt::format(
        "<ellipse cx='{:.1f}' cy='{:.1f}' rx='{:.2f}' ry='{:.2f}' fill='{}'/>\n",
        p.x, p.y, rx, ry, color_attr(p.rgba));
}

void SvgWriter::render_rect(const Primitive& p, std::string& out) {
    if (p.filled) {
        out += fmt::format(
            "<rect x='{:.1f}' y='{:.1f}' width='{:.1f}' height='{:.1f}' fill='{}'/>\n",
            p.x, p.y, p.width, p.height, color_attr(p.rgba));
    } else {
        out += fmt::format(
            "<rect x='{:.1f}' y='{:.1f}' width='{:.1f}' height='{:.1f}' "
            "fill='none' stroke='{}' stroke-width='{:.2f}'/>\n",
            p.x, p.y, p.width, p.height, color_attr(p.rgba), p.thickness);
    }
}

void SvgWriter::render_bezier(const Primitive& p, std::string& out) {
    // points: [x1,y1, cx1,cy1, cx2,cy2, x2,y2]
    if (p.points.size() < 8) return;
    out += fmt::format(
        "<path d='M{:.1f},{:.1f} C{:.1f},{:.1f} {:.1f},{:.1f} {:.1f},{:.1f}' "
        "fill='none' stroke='{}' stroke-width='{:.2f}' stroke-linecap='round'/>\n",
        p.points[0], p.points[1], p.points[2], p.points[3],
        p.points[4], p.points[5], p.points[6], p.points[7],
        color_attr(p.rgba), p.thickness);
}

void SvgWriter::render_stroke(const Primitive& p, std::string& out) {
    if (p.points.size() < 4) return;
    out += fmt::format("<polyline points='");
    for (size_t i = 0; i < p.points.size(); i += 2) {
        if (i > 0) out += " ";
        out += fmt::format("{:.1f},{:.1f}", p.points[i], p.points[i + 1]);
    }
    out += fmt::format(
        "' fill='none' stroke='{}' stroke-width='{:.2f}' "
        "stroke-linecap='round' stroke-linejoin='round'/>\n",
        color_attr(p.rgba), p.thickness);
}

void SvgWriter::render_path(const Primitive& p, std::string& out) {
    if (p.path_data.empty()) return;
    if (p.filled) {
        out += fmt::format(
            "<path d='{}' fill='{}' stroke='none'/>\n",
            p.path_data, color_attr(p.rgba));
    } else {
        out += fmt::format(
            "<path d='{}' fill='none' stroke='{}' stroke-width='{:.2f}' "
            "stroke-linecap='round' stroke-linejoin='round'/>\n",
            p.path_data, color_attr(p.rgba), p.thickness);
    }
}

std::string SvgWriter::render(const Scene& scene) {
    std::string svg;
    svg.reserve(scene.primitives.size() * 120);

    if (scene.background_color == "transparent" || scene.background_color.empty()) {
        svg += fmt::format(
            "<svg xmlns='http://www.w3.org/2000/svg' "
            "width='{}' height='{}' viewBox='0 0 {} {}'>\n",
            scene.width, scene.height, scene.width, scene.height);
    } else {
        svg += fmt::format(
            "<svg xmlns='http://www.w3.org/2000/svg' "
            "width='{}' height='{}' viewBox='0 0 {} {}'>\n"
            "<rect width='100%' height='100%' fill='{}'/>\n",
            scene.width, scene.height, scene.width, scene.height,
            scene.background_color);
    }

    for (const auto& p : scene.primitives) {
        switch (p.type) {
            case PrimitiveType::Glyph:    render_glyph(p, svg);    break;
            case PrimitiveType::Dot:      render_dot(p, svg);      break;
            case PrimitiveType::Line:     render_line(p, svg);     break;
            case PrimitiveType::Triangle: render_triangle(p, svg); break;
            case PrimitiveType::Circle:   render_circle(p, svg);   break;
            case PrimitiveType::Ellipse:  render_ellipse(p, svg);  break;
            case PrimitiveType::Rect:     render_rect(p, svg);     break;
            case PrimitiveType::Bezier:   render_bezier(p, svg);   break;
            case PrimitiveType::Stroke:   render_stroke(p, svg);   break;
            case PrimitiveType::Path:     render_path(p, svg);     break;
        }
    }

    svg += "</svg>\n";
    return svg;
}

void SvgWriter::save(const Scene& scene, const std::filesystem::path& path) {
    std::ofstream file(path);
    file << render(scene);
}

} // namespace lumina
