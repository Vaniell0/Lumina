#include "lumina/coordinator.hpp"
#include "lumina/analyzer.hpp"
#include "lumina/style_module.hpp"
#include "lumina/styles/ascii.hpp"
#include "lumina/styles/manga.hpp"

#include <spdlog/spdlog.h>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <fstream>

namespace lumina {

// ── Style name ↔ index mapping ──────────────────────────────────

static const std::array<std::string, NUM_STYLES> STYLE_NAMES = {
    "ascii", "mosaic", "stipple", "hatching", "contour", "voronoi"
};

// ── Coordinator ─────────────────────────────────────────────────

Coordinator::Coordinator(const std::filesystem::path& models_dir)
    : m_models_dir(models_dir)
{
    // Load style models
    for (int i = 0; i < NUM_STYLES; ++i) {
        auto path = models_dir / (STYLE_NAMES[i] + ".lmw");
        if (std::filesystem::exists(path)) {
            m_style_models[i] = std::make_unique<neural::Model>(path);
            if (!m_style_models[i]->valid()) {
                m_style_models[i].reset();
            }
        }
    }

    // Load segmenter
    auto seg_path = models_dir / "segmenter.lmw";
    if (std::filesystem::exists(seg_path)) {
        m_segmenter = std::make_unique<neural::Segmenter>(seg_path);
        if (!m_segmenter->valid()) {
            m_segmenter.reset();
        }
    }

    // Load CharGrid model
    auto cg_path = models_dir / "chargrid.lmw";
    if (std::filesystem::exists(cg_path)) {
        m_chargrid = std::make_unique<neural::CharGridModel>(cg_path);
        if (!m_chargrid->valid()) {
            m_chargrid.reset();
        }
    }

    // Load Manga model — try v2 unified format first, then legacy
    if (std::filesystem::exists(models_dir) && std::filesystem::is_directory(models_dir)) {
        for (auto& entry : std::filesystem::directory_iterator(models_dir)) {
            if (entry.path().extension() != ".lmw") continue;
            try {
                // Quick-peek the version by reading first 8 bytes
                std::ifstream peek(entry.path(), std::ios::binary);
                uint32_t magic, ver;
                peek.read(reinterpret_cast<char*>(&magic), 4);
                peek.read(reinterpret_cast<char*>(&ver), 4);
                if (magic != neural::LMW_MAGIC || ver != neural::LMW_VERSION_2) continue;
                peek.close();

                auto wf = neural::WeightFile::load(entry.path());
                if (wf.meta("model_family") == "manga") {
                    m_manga_unified = std::make_unique<neural::MangaModelUnified>(entry.path());
                    if (!m_manga_unified->valid()) {
                        m_manga_unified.reset();
                    } else {
                        spdlog::info("Loaded unified manga model from {}", entry.path().filename().string());
                        break;
                    }
                }
            } catch (...) {
                // Not a v2 file or not manga — skip
            }
        }
    }

    // Fallback: legacy manga models
    if (!m_manga_unified) {
        auto mg_v2_path = models_dir / "manga_v2.lmw";
        if (std::filesystem::exists(mg_v2_path)) {
            m_manga_v2 = std::make_unique<neural::MangaModelV2>(mg_v2_path);
            if (!m_manga_v2->valid()) {
                m_manga_v2.reset();
            }
        }
        auto mg_path = models_dir / "manga.lmw";
        if (std::filesystem::exists(mg_path)) {
            m_manga = std::make_unique<neural::MangaModel>(mg_path);
            if (!m_manga->valid()) {
                m_manga.reset();
            }
        }
    }

    auto loaded = loaded_styles();
    spdlog::info("Coordinator: loaded {} models, segmenter: {}, chargrid: {}, manga: {}",
                 loaded.size(), has_segmenter() ? "yes" : "no",
                 has_chargrid() ? "yes" : "no",
                 has_manga() ? "yes" : "no");
}

bool Coordinator::has_model(const std::string& style) const {
    int idx = static_cast<int>(style_id_from_name(style));
    return m_style_models[idx] != nullptr;
}

bool Coordinator::has_segmenter() const {
    return m_segmenter != nullptr;
}

bool Coordinator::has_chargrid() const {
    return m_chargrid != nullptr;
}

bool Coordinator::has_manga() const {
    return m_manga_unified != nullptr || m_manga_v2 != nullptr || m_manga != nullptr;
}

std::vector<std::string> Coordinator::loaded_styles() const {
    std::vector<std::string> result;
    for (int i = 0; i < NUM_STYLES; ++i) {
        if (m_style_models[i]) {
            result.push_back(STYLE_NAMES[i]);
        }
    }
    return result;
}

neural::Tensor Coordinator::prepare_input(const cv::Mat& image, int target_size) const {
    cv::Mat resized;
    cv::resize(image, resized, cv::Size(target_size, target_size),
               0, 0, cv::INTER_AREA);
    return neural::Tensor::from_cv(resized);
}

// ── Render dispatch ─────────────────────────────────────────────

Scene Coordinator::render(const std::filesystem::path& image_path,
                          const CoordinatorConfig& config) const {
    cv::Mat image = cv::imread(image_path.string());
    if (image.empty()) {
        spdlog::error("Cannot load image: {}", image_path.string());
        return {};
    }

    if (m_mode == Mode::Algorithmic) {
        // Fallback to algorithmic rendering
        ImageAnalyzer analyzer(image_path);
        auto maps = analyzer.analyze();

        RenderConfig rc;
        rc.quality = config.quality;

        // Use first requested style, or ascii as default
        std::string style_name = config.styles.empty() ? "ascii" : config.styles[0];
        StylePtr style;
        if (style_name == "ascii")         style = std::make_unique<AsciiStyle>();
        else if (style_name == "manga")    style = std::make_unique<MangaStyle>();
        else                               style = std::make_unique<AsciiStyle>();

        return style->generate(maps, rc);
    }

    if (m_mode == Mode::CharGrid) {
        return render_chargrid(image, config);
    }

    if (m_mode == Mode::Manga) {
        return render_manga(image, config);
    }

    if (m_mode == Mode::SingleStyle) {
        std::string style_name = config.styles.empty() ? "ascii" : config.styles[0];
        return render_single(image, style_id_from_name(style_name), config);
    }

    // Mixed mode
    return render_mixed(image, config);
}

Scene Coordinator::render_single(const cv::Mat& image,
                                  StyleId style,
                                  const CoordinatorConfig& config) const {
    int sid = static_cast<int>(style);

    if (!m_style_models[sid]) {
        spdlog::warn("Model '{}' not loaded, falling back to algorithmic",
                     style_id_name(style));
        // Fallback: create a simple scene
        Scene scene;
        scene.width  = config.target_size;
        scene.height = config.target_size;
        scene.style_name = style_id_name(style);
        return scene;
    }

    auto input = prepare_input(image, config.target_size);
    auto output = m_style_models[sid]->forward(input);
    cv::Mat output_mat = output.to_cv();

    return m_compositor.compose_single(
        image, output_mat, style,
        config.target_size, config.target_size);
}

Scene Coordinator::render_mixed(const cv::Mat& image,
                                 const CoordinatorConfig& config) const {
    auto input = prepare_input(image, config.target_size);

    // Get style map from segmenter (or uniform distribution as fallback)
    StyleMap style_map;
    if (m_segmenter) {
        auto seg_out = m_segmenter->forward(input);
        style_map = StyleMap::from_tensor(seg_out);
    } else {
        // Uniform: all styles equally weighted
        style_map.h = config.target_size;
        style_map.w = config.target_size;
        int hw = style_map.h * style_map.w;
        float uniform = 1.0f / NUM_STYLES;
        for (int s = 0; s < NUM_STYLES; ++s) {
            style_map.style_probs[s].assign(hw, uniform);
        }
    }

    // Determine which styles to run
    std::vector<int> active_styles;
    if (config.styles.empty()) {
        for (int i = 0; i < NUM_STYLES; ++i) {
            if (m_style_models[i]) active_styles.push_back(i);
        }
    } else {
        for (const auto& name : config.styles) {
            int idx = static_cast<int>(style_id_from_name(name));
            if (m_style_models[idx]) active_styles.push_back(idx);
        }
    }

    if (active_styles.empty()) {
        spdlog::warn("No neural models loaded, returning empty scene");
        Scene scene;
        scene.width  = config.target_size;
        scene.height = config.target_size;
        scene.style_name = "mixed";
        return scene;
    }

    // Run each active style model
    std::array<cv::Mat, NUM_STYLES> style_outputs;
    // Initialize all with a blank image
    for (int i = 0; i < NUM_STYLES; ++i) {
        style_outputs[i] = cv::Mat::zeros(config.target_size, config.target_size, CV_8UC3);
    }

    for (int sid : active_styles) {
        auto out = m_style_models[sid]->forward(input);
        style_outputs[sid] = out.to_cv();
        spdlog::debug("Ran model '{}' forward pass", STYLE_NAMES[sid]);
    }

    return m_compositor.compose(
        image, style_map, style_outputs,
        config.target_size, config.target_size);
}

Scene Coordinator::render_chargrid(const cv::Mat& image,
                                    const CoordinatorConfig& config) const {
    if (!m_chargrid) {
        spdlog::error("CharGrid model not loaded");
        Scene scene;
        scene.width = config.target_size;
        scene.height = config.target_size;
        scene.style_name = "chargrid";
        return scene;
    }

    // Native resolution — model is fully convolutional, no resize needed.
    // Round to multiple of 4 for clean MaxPool2x2 divisions.
    int w = (image.cols / 4) * 4;
    int h = (image.rows / 4) * 4;
    if (w < 4) w = 4;
    if (h < 4) h = 4;

    cv::Mat resized;
    cv::resize(image, resized, cv::Size(w, h), 0, 0, cv::INTER_AREA);
    auto input = neural::Tensor::from_cv(resized);
    auto output = m_chargrid->forward(input);

    return m_chargrid->to_scene(output, w, h);
}

// ── Vectorize manga raster → SVG primitives ─────────────────────
// Takes grayscale manga raster (from neural net) and extracts:
//   1. Flat tone regions → Rect (run-length merged)
//   2. Edge contours → Bezier + Stroke (Canny + Catmull-Rom)

static Scene vectorize_manga(const cv::Mat& raster) {
    Scene scene;
    scene.width = raster.cols;
    scene.height = raster.rows;
    scene.style_name = "manga";
    scene.background_color = "#ffffff";

    cv::Mat gray;
    if (raster.channels() == 3)
        cv::cvtColor(raster, gray, cv::COLOR_BGR2GRAY);
    else
        gray = raster;

    // ── Layer 1: Flat tone fills (Rect) ──────────────────────────
    // Quantize to 6 tones, run-length merge horizontally
    static constexpr uint8_t TONES[]  = {255, 230, 195, 160, 120, 70};
    static constexpr float BOUNDS[]   = {240, 210, 175, 140, 95};
    static constexpr int N_TONES = 6;

    cv::Mat smoothed;
    cv::GaussianBlur(gray, smoothed, cv::Size(0, 0), 1.5);

    int cell = 2;
    for (int cy = 0; cy < smoothed.rows; cy += cell) {
        int h = std::min(cell, smoothed.rows - cy);
        int run_start = 0;
        int run_tone = -1;

        for (int cx = 0; cx <= smoothed.cols; cx += cell) {
            int w = std::min(cell, smoothed.cols - cx);
            int tone = -1;
            if (cx < smoothed.cols && w > 0) {
                float br = static_cast<float>(cv::mean(smoothed(cv::Rect(cx, cy, w, h)))[0]);
                tone = N_TONES - 1;
                for (int i = 0; i < N_TONES - 1; ++i) {
                    if (br >= BOUNDS[i]) { tone = i; break; }
                }
            }
            if (tone == run_tone && cx < smoothed.cols) continue;

            if (run_tone >= 0 && cx > run_start && TONES[run_tone] < 255) {
                uint8_t g = TONES[run_tone];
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
            run_start = cx;
            run_tone = tone;
        }
    }

    // ── Layer 2: Edge contours (Bezier + Stroke) ─────────────────
    cv::Mat edges;
    cv::Canny(gray, edges, 30, 90, 3, true);

    // Filter small noise
    cv::Mat labels, stats, centroids;
    int n_labels = cv::connectedComponentsWithStats(edges, labels, stats, centroids);
    cv::Mat clean = cv::Mat::zeros(edges.size(), CV_8U);
    for (int i = 1; i < n_labels; ++i) {
        if (stats.at<int>(i, cv::CC_STAT_AREA) >= 8) {
            cv::Mat mask = (labels == i);
            clean.setTo(255, mask);
        }
    }

    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(clean, contours, cv::RETR_LIST, cv::CHAIN_APPROX_NONE);

    uint32_t black = Primitive::pack_rgba(0, 0, 0);

    for (auto& contour : contours) {
        float arc = static_cast<float>(cv::arcLength(contour, false));
        if (arc < 10.0f) continue;

        int n_pts = static_cast<int>(contour.size());

        // Thickness from local darkness
        std::vector<float> thk(n_pts);
        for (int i = 0; i < n_pts; ++i) {
            int px = std::clamp(contour[i].x, 0, gray.cols - 1);
            int py = std::clamp(contour[i].y, 0, gray.rows - 1);
            float darkness = 1.0f - gray.at<uchar>(py, px) / 255.0f;
            thk[i] = 0.5f + darkness * 1.5f;  // [0.5, 2.0]

            // Taper ends
            int taper = std::min(4, n_pts / 4);
            if (i < taper) thk[i] *= static_cast<float>(i + 1) / (taper + 1);
            if (i > n_pts - 1 - taper) thk[i] *= static_cast<float>(n_pts - i) / (taper + 1);
        }

        // Subsample
        int step = std::max(1, n_pts / 50);
        std::vector<cv::Point> pts;
        std::vector<float> pt_thk;
        for (int i = 0; i < n_pts; i += step) {
            pts.push_back(contour[i]);
            pt_thk.push_back(thk[i]);
        }
        if (pts.back() != contour.back()) {
            pts.push_back(contour.back());
            pt_thk.push_back(thk.back());
        }

        int ns = static_cast<int>(pts.size());

        if (ns >= 8) {
            // Catmull-Rom → Bezier
            for (int i = 0; i + 3 < ns; ++i) {
                auto& p0 = pts[i]; auto& p1 = pts[i+1];
                auto& p2 = pts[i+2]; auto& p3 = pts[i+3];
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
                p.thickness = (pt_thk[i+1] + pt_thk[i+2]) * 0.5f;
                p.rgba = black;
                scene.primitives.push_back(std::move(p));
            }
        } else if (ns >= 2) {
            Primitive p;
            p.type = PrimitiveType::Stroke;
            p.rgba = black;
            float avg = 0;
            for (float t : pt_thk) avg += t;
            p.thickness = avg / ns;
            for (auto& pt : pts) {
                p.points.push_back(static_cast<float>(pt.x));
                p.points.push_back(static_cast<float>(pt.y));
            }
            scene.primitives.push_back(std::move(p));
        }
    }

    return scene;
}

Scene Coordinator::render_manga(const cv::Mat& image,
                                 const CoordinatorConfig& config) const {
    if (!has_manga()) {
        spdlog::error("Manga model not loaded");
        Scene scene;
        scene.width = config.target_size;
        scene.height = config.target_size;
        scene.style_name = "manga";
        return scene;
    }

    // Native resolution, round to multiple of 8 (3 MaxPool2d layers)
    int w = (image.cols / 8) * 8;
    int h = (image.rows / 8) * 8;
    if (w < 8) w = 8;
    if (h < 8) h = 8;

    cv::Mat resized;
    cv::resize(image, resized, cv::Size(w, h), 0, 0, cv::INTER_AREA);
    auto input = neural::Tensor::from_cv(resized);

    // Prefer unified > V2 > V1
    neural::Tensor output = m_manga_unified
        ? m_manga_unified->forward(input)
        : m_manga_v2
            ? m_manga_v2->forward(input)
            : m_manga->forward(input);
    cv::Mat output_mat = output.to_cv();

    // Vectorize neural raster → SVG primitives
    return vectorize_manga(output_mat);
}

cv::Mat Coordinator::render_manga_raster(const cv::Mat& image) const {
    if (!has_manga()) {
        spdlog::error("Manga model not loaded");
        return {};
    }

    int w = (image.cols / 8) * 8;
    int h = (image.rows / 8) * 8;
    if (w < 8) w = 8;
    if (h < 8) h = 8;

    cv::Mat resized;
    cv::resize(image, resized, cv::Size(w, h), 0, 0, cv::INTER_AREA);
    auto input = neural::Tensor::from_cv(resized);
    auto output = m_manga_unified
        ? m_manga_unified->forward(input)
        : m_manga_v2
            ? m_manga_v2->forward(input)
            : m_manga->forward(input);
    return output.to_cv();
}

} // namespace lumina
