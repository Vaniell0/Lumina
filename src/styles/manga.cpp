#include "lumina/styles/manga.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <opencv2/imgproc.hpp>

namespace lumina {

// Palette helpers unused in B&W manga but kept for API compatibility
std::vector<MangaStyle::Color>
MangaStyle::extract_palette(const cv::Mat&, int) const { return {}; }
int MangaStyle::nearest_palette(const Color&, const std::vector<Color>&) const { return 0; }

// ── Layer 1: Flat Color Base (Rect) ─────────────────────────────
// Poster-style grayscale: bilateral smooth → threshold into 4 tones

void MangaStyle::generate_flat_base(const AnalysisMaps& maps,
                                     const RenderConfig& config,
                                     Scene& scene) {
    cv::Mat smoothed;
    cv::bilateralFilter(maps.grayscale, smoothed, 11, 80, 80);

    // 8 tonal zones for volume: paper → deep shadow
    static constexpr uint8_t LEVELS[] = {255, 240, 220, 195, 170, 145, 115, 80};
    static constexpr float THRESHOLDS[] = {235.0f, 210.0f, 185.0f, 160.0f, 135.0f, 105.0f, 70.0f};
    static constexpr int N_LEVELS = 8;

    int cell = std::max(config.min_block_size / 2, 2);

    for (int cy = 0; cy < smoothed.rows; cy += cell) {
        int h = std::min(cell, smoothed.rows - cy);
        int run_start = 0;
        int run_level = -1;

        for (int cx = 0; cx <= smoothed.cols; cx += cell) {
            int w = std::min(cell, smoothed.cols - cx);

            int level = -1;
            if (cx < smoothed.cols && w > 0) {
                float br = static_cast<float>(cv::mean(smoothed(cv::Rect(cx, cy, w, h)))[0]);
                level = N_LEVELS - 1; // darkest by default
                for (int i = 0; i < N_LEVELS - 1; ++i) {
                    if (br >= THRESHOLDS[i]) { level = i; break; }
                }
            }

            if (level == run_level && cx < smoothed.cols) continue;

            // Flush run
            if (run_level >= 0 && cx > run_start) {
                // Skip pure white runs — background already white
                if (LEVELS[run_level] < 255) {
                    uint8_t g = LEVELS[run_level];
                    Primitive p;
                    p.type = PrimitiveType::Rect;
                    p.x = static_cast<float>(run_start);
                    p.y = static_cast<float>(cy);
                    p.width = static_cast<float>(cx - run_start);
                    p.height = static_cast<float>(h);
                    p.rgba = Primitive::pack_rgba(g, g, g);
                    p.filled = true;
                    scene.primitives.push_back(std::move(p));
                }
            }

            run_start = cx;
            run_level = level;
        }
    }
}

// ── Layer 2: Screentone (Dot) ───────────────────────────────────
// Classic manga halftone: regular dot grid at 45°, size varies with brightness.
// Only in the mid-tone band. Bright stays clean, dark gets hatching.

void MangaStyle::generate_screentone(const AnalysisMaps& maps,
                                      const RenderConfig& config,
                                      Scene& scene) {
    // Tight grid for fine screentone dots
    int cell = std::max(config.min_block_size, 3) * 2;
    float angle_rad = M_PI / 4.0f;
    float cos_a = std::cos(angle_rad);
    float sin_a = std::sin(angle_rad);

    uint32_t black = Primitive::pack_rgba(0, 0, 0);

    // Smooth to avoid noisy dots
    cv::Mat smooth;
    cv::GaussianBlur(maps.grayscale, smooth, cv::Size(0, 0), 3.0);

    for (int cy = 0; cy < smooth.rows; cy += cell) {
        for (int cx = 0; cx < smooth.cols; cx += cell) {
            int w = std::min(cell, smooth.cols - cx);
            int h = std::min(cell, smooth.rows - cy);
            if (w <= 0 || h <= 0) continue;

            float br = static_cast<float>(cv::mean(smooth(cv::Rect(cx, cy, w, h)))[0]);

            // Wide mid-tone band: 80-200 for proper volume
            if (br > 200.0f || br < 80.0f) continue;

            float density = 1.0f - (br - 80.0f) / 120.0f;
            float radius = cell * 0.12f * density;
            if (radius < 0.5f) continue;

            // Rotated grid snap
            float center_x = cx + w * 0.5f;
            float center_y = cy + h * 0.5f;

            float rx = center_x * cos_a - center_y * sin_a;
            float ry = center_x * sin_a + center_y * cos_a;
            rx = std::round(rx / cell) * cell;
            ry = std::round(ry / cell) * cell;
            float fx = rx * cos_a + ry * sin_a;
            float fy = -rx * sin_a + ry * cos_a;

            Primitive p;
            p.type = PrimitiveType::Dot;
            p.x = fx;
            p.y = fy;
            p.size = radius * 2.0f;
            p.rgba = black;
            p.filled = true;
            scene.primitives.push_back(std::move(p));
        }
    }
}

// ── Layer 3: Shadow Hatching (Line) ─────────────────────────────
// Cross-hatching in dark areas (brightness < 80)

void MangaStyle::generate_shadow_hatching(const AnalysisMaps& maps,
                                           const RenderConfig& config,
                                           Scene& scene) {
    int cell = std::max(config.min_block_size, 4) * 2;
    uint32_t black = Primitive::pack_rgba(0, 0, 0);

    for (int cy = 0; cy < maps.grayscale.rows; cy += cell) {
        for (int cx = 0; cx < maps.grayscale.cols; cx += cell) {
            int w = std::min(cell, maps.grayscale.cols - cx);
            int h = std::min(cell, maps.grayscale.rows - cy);
            if (w <= 0 || h <= 0) continue;

            float br = static_cast<float>(cv::mean(maps.grayscale(cv::Rect(cx, cy, w, h)))[0]);
            if (br >= 80.0f) continue;

            int n_lines = std::max(1, static_cast<int>((80.0f - br) / 80.0f * 5.0f));

            int mid_y = std::min(cy + h / 2, maps.orientation.rows - 1);
            int mid_x = std::min(cx + w / 2, maps.orientation.cols - 1);
            float angle = maps.orientation.at<float>(mid_y, mid_x);

            float ca = std::cos(angle), sa = std::sin(angle);
            float px = -sa, py = ca;

            float cx_f = cx + w * 0.5f, cy_f = cy + h * 0.5f;
            float half = cell * 0.45f;
            float spacing = static_cast<float>(cell) / (n_lines + 1);

            for (int i = 0; i < n_lines; ++i) {
                float off = (i - (n_lines - 1) * 0.5f) * spacing;
                Primitive p;
                p.type = PrimitiveType::Line;
                p.x  = cx_f + px * off - ca * half;
                p.y  = cy_f + py * off - sa * half;
                p.x2 = cx_f + px * off + ca * half;
                p.y2 = cy_f + py * off + sa * half;
                p.thickness = 0.8f;
                p.rgba = black;
                scene.primitives.push_back(std::move(p));
            }

            // Cross-hatching
            if (n_lines >= 3) {
                float ca2 = std::cos(angle + 1.5708f), sa2 = std::sin(angle + 1.5708f);
                float px2 = -sa2, py2 = ca2;
                int n2 = n_lines / 2;
                float sp2 = static_cast<float>(cell) / (n2 + 1);
                for (int i = 0; i < n2; ++i) {
                    float off = (i - (n2 - 1) * 0.5f) * sp2;
                    Primitive p;
                    p.type = PrimitiveType::Line;
                    p.x  = cx_f + px2 * off - ca2 * half;
                    p.y  = cy_f + py2 * off - sa2 * half;
                    p.x2 = cx_f + px2 * off + ca2 * half;
                    p.y2 = cy_f + py2 * off + sa2 * half;
                    p.thickness = 0.6f;
                    p.rgba = black;
                    scene.primitives.push_back(std::move(p));
                }
            }
        }
    }
}

// ── Layer 4: Cel-Shade Boundaries (Line) ────────────────────────
// Selective internal detail lines — Canny with high thresholds

void MangaStyle::generate_cel_boundaries(const AnalysisMaps& maps,
                                          [[maybe_unused]] const RenderConfig& config,
                                          Scene& scene) {
    // High Canny thresholds → only meaningful structural edges
    cv::Mat edges;
    cv::Canny(maps.grayscale, edges, 80, 180);

    // Exclude strong edges (handled by ink outlines in layer 5)
    cv::Mat strong;
    cv::threshold(maps.edges, strong, 160, 255, cv::THRESH_BINARY);
    edges.setTo(0, strong);

    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(edges, contours, cv::RETR_LIST, cv::CHAIN_APPROX_SIMPLE);

    uint32_t dark = Primitive::pack_rgba(30, 30, 30);

    for (auto& contour : contours) {
        if (contour.size() < 3) continue;

        std::vector<cv::Point> simp;
        cv::approxPolyDP(contour, simp, 2.5, false);
        if (simp.size() < 2) continue;
        if (cv::arcLength(simp, false) < 12.0f) continue;

        for (size_t i = 0; i + 1 < simp.size(); ++i) {
            Primitive p;
            p.type = PrimitiveType::Line;
            p.x  = static_cast<float>(simp[i].x);
            p.y  = static_cast<float>(simp[i].y);
            p.x2 = static_cast<float>(simp[i + 1].x);
            p.y2 = static_cast<float>(simp[i + 1].y);
            p.thickness = 0.5f;
            p.rgba = dark;
            scene.primitives.push_back(std::move(p));
        }
    }
}

// ── Layer 5: Ink Outlines (Stroke + Bezier) ─────────────────────
// Bilateral pre-filter + Canny (clean 1px connected lines) + XDoG
// edge strength for artistic brush-thickness modulation.

void MangaStyle::generate_ink_outlines(const AnalysisMaps& maps,
                                        const RenderConfig& config,
                                        Scene& scene) {
    float base_thickness = config.ink_thickness * 0.5f;  // Thinner ink lines

    // ── Step 1: Strong bilateral pre-filter (2 passes) ──
    cv::Mat pre1, pre2;
    cv::bilateralFilter(maps.grayscale, pre1, 9, 75, 75);
    cv::bilateralFilter(pre1, pre2, 9, 75, 75);

    // ── Step 2: Canny edge detection — 1px connected lines ──
    cv::Mat edges;
    cv::Canny(pre2, edges, 40, 100, 3, true);  // L2 gradient

    // ── Step 3: XDoG edge-strength map for thickness modulation ──
    cv::Mat gray_f;
    pre2.convertTo(gray_f, CV_32F, 1.0 / 255.0);
    float sigma = 1.5f;
    cv::Mat g1, g2;
    cv::GaussianBlur(gray_f, g1, cv::Size(0, 0), sigma);
    cv::GaussianBlur(gray_f, g2, cv::Size(0, 0), sigma * 1.6f);
    cv::Mat edge_strength;
    cv::subtract(g2, g1, edge_strength);  // positive at strong edges
    double minv, maxv;
    cv::minMaxLoc(edge_strength, &minv, &maxv);
    if (maxv > minv) edge_strength = (edge_strength - minv) / (maxv - minv);

    // ── Step 4: Filter small noise components ──
    cv::Mat labels, stats, centroids;
    int n_labels = cv::connectedComponentsWithStats(edges, labels, stats, centroids);

    std::vector<bool> keep(n_labels, false);
    for (int i = 1; i < n_labels; ++i) {
        if (stats.at<int>(i, cv::CC_STAT_AREA) >= 12) keep[i] = true;
    }

    cv::Mat clean_edges = cv::Mat::zeros(edges.size(), CV_8U);
    for (int y = 0; y < labels.rows; ++y) {
        const int* lr = labels.ptr<int>(y);
        uchar* cr = clean_edges.ptr<uchar>(y);
        for (int x = 0; x < labels.cols; ++x) {
            if (lr[x] > 0 && keep[lr[x]]) cr[x] = 255;
        }
    }

    // ── Step 5: Extract contours ──
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(clean_edges, contours, cv::RETR_LIST, cv::CHAIN_APPROX_NONE);

    uint32_t black = Primitive::pack_rgba(0, 0, 0);

    for (auto& contour : contours) {
        float arc = static_cast<float>(cv::arcLength(contour, false));
        if (arc < 20.0f) continue;

        int n_pts = static_cast<int>(contour.size());

        // ── Curvature-based variable thickness ──
        std::vector<float> thicknesses(n_pts);
        for (int i = 0; i < n_pts; ++i) {
            int prev = (i - 1 + n_pts) % n_pts;
            int next = (i + 1) % n_pts;

            float v1x = static_cast<float>(contour[i].x - contour[prev].x);
            float v1y = static_cast<float>(contour[i].y - contour[prev].y);
            float v2x = static_cast<float>(contour[next].x - contour[i].x);
            float v2y = static_cast<float>(contour[next].y - contour[i].y);

            float cross = v1x * v2y - v1y * v2x;
            float dot_v = v1x * v2x + v1y * v2y;
            float curvature = std::abs(std::atan2(cross, dot_v));

            // XDoG edge strength modulates thickness (stronger edge = thicker ink)
            int px = std::clamp(contour[i].x, 0, edge_strength.cols - 1);
            int py = std::clamp(contour[i].y, 0, edge_strength.rows - 1);
            float strength = edge_strength.at<float>(py, px);

            float t = base_thickness * (1.0f + curvature * 1.2f) * (0.6f + strength * 0.8f);
            t = std::clamp(t, 0.4f, base_thickness * 2.0f);

            // Taper ends for brush feel
            int taper = std::min(5, n_pts / 4);
            if (i < taper) t *= 0.2f + 0.8f * (static_cast<float>(i) / taper);
            if (i > n_pts - 1 - taper)
                t *= 0.2f + 0.8f * (static_cast<float>(n_pts - 1 - i) / taper);

            thicknesses[i] = t;
        }

        // ── Subsample to manageable point count ──
        int step = std::max(1, n_pts / 60);
        std::vector<cv::Point> pts;
        std::vector<float> thk;
        for (int i = 0; i < n_pts; i += step) {
            pts.push_back(contour[i]);
            thk.push_back(thicknesses[i]);
        }
        if (pts.back() != contour.back()) {
            pts.push_back(contour.back());
            thk.push_back(thicknesses.back());
        }

        int ns = static_cast<int>(pts.size());

        if (ns >= 10) {
            // Catmull-Rom → Bezier for smooth brush curves
            for (int i = 0; i + 3 < ns; ++i) {
                auto& p0 = pts[i];
                auto& p1 = pts[i + 1];
                auto& p2 = pts[i + 2];
                auto& p3 = pts[i + 3];

                float cp1x = p1.x + (p2.x - p0.x) / 6.0f;
                float cp1y = p1.y + (p2.y - p0.y) / 6.0f;
                float cp2x = p2.x - (p3.x - p1.x) / 6.0f;
                float cp2y = p2.y - (p3.y - p1.y) / 6.0f;

                Primitive p;
                p.type = PrimitiveType::Bezier;
                p.points = {
                    static_cast<float>(p1.x), static_cast<float>(p1.y),
                    cp1x, cp1y, cp2x, cp2y,
                    static_cast<float>(p2.x), static_cast<float>(p2.y)
                };
                p.thickness = (thk[i + 1] + thk[i + 2]) * 0.5f;
                p.rgba = black;
                scene.primitives.push_back(std::move(p));
            }
        } else {
            // Short contour → Stroke polyline
            Primitive p;
            p.type = PrimitiveType::Stroke;
            p.rgba = black;
            float avg = 0;
            for (float t : thk) avg += t;
            p.thickness = avg / ns;
            for (auto& pt : pts) {
                p.points.push_back(static_cast<float>(pt.x));
                p.points.push_back(static_cast<float>(pt.y));
            }
            scene.primitives.push_back(std::move(p));
        }
    }
}

// ── Main generate ───────────────────────────────────────────────

Scene MangaStyle::generate(const AnalysisMaps& maps,
                            const RenderConfig& config) {
    Scene scene;
    scene.width = maps.grayscale.cols;
    scene.height = maps.grayscale.rows;
    scene.style_name = "manga";
    scene.background_color = "#ffffff";

    generate_flat_base(maps, config, scene);
    generate_screentone(maps, config, scene);
    generate_shadow_hatching(maps, config, scene);
    generate_cel_boundaries(maps, config, scene);
    generate_ink_outlines(maps, config, scene);

    return scene;
}

} // namespace lumina
