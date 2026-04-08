#include "lumina/analyzer.hpp"
#include "lumina/core.hpp"
#include "lumina/output/svg_writer.hpp"
#include "lumina/style_module.hpp"
#include "lumina/styles/ascii.hpp"
#include "lumina/styles/manga.hpp"
#include "lumina/coordinator.hpp"

#include <spdlog/spdlog.h>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <filesystem>
#include <string>

// ── PNG rasterizer ──────────────────────────────────────────────
// Render Scene primitives to cv::Mat for direct PNG output.

static cv::Mat rasterize_scene(const lumina::Scene& scene) {
    cv::Scalar bg(255, 255, 255);
    if (scene.background_color == "#000000") bg = {0, 0, 0};

    cv::Mat img(scene.height, scene.width, CV_8UC3, bg);

    for (const auto& p : scene.primitives) {
        uint8_t r = (p.rgba >> 24) & 0xFF;
        uint8_t g = (p.rgba >> 16) & 0xFF;
        uint8_t b = (p.rgba >> 8)  & 0xFF;
        cv::Scalar color(b, g, r);  // BGR

        switch (p.type) {
        case lumina::PrimitiveType::Rect:
            cv::rectangle(img,
                cv::Rect(static_cast<int>(p.x), static_cast<int>(p.y),
                         static_cast<int>(p.width), static_cast<int>(p.height)),
                color, p.filled ? cv::FILLED : 1);
            break;
        case lumina::PrimitiveType::Dot:
            cv::circle(img,
                cv::Point(static_cast<int>(p.x), static_cast<int>(p.y)),
                std::max(1, static_cast<int>(p.size * 0.5f)),
                color, p.filled ? cv::FILLED : 1);
            break;
        case lumina::PrimitiveType::Line:
            cv::line(img,
                cv::Point(static_cast<int>(p.x), static_cast<int>(p.y)),
                cv::Point(static_cast<int>(p.x2), static_cast<int>(p.y2)),
                color, std::max(1, static_cast<int>(p.thickness)));
            break;
        case lumina::PrimitiveType::Stroke:
            for (size_t i = 0; i + 3 < p.points.size(); i += 2) {
                cv::line(img,
                    cv::Point(static_cast<int>(p.points[i]), static_cast<int>(p.points[i+1])),
                    cv::Point(static_cast<int>(p.points[i+2]), static_cast<int>(p.points[i+3])),
                    color, std::max(1, static_cast<int>(p.thickness)));
            }
            break;
        case lumina::PrimitiveType::Bezier:
            // Approximate bezier as polyline
            if (p.points.size() >= 8) {
                std::vector<cv::Point2f> ctrl = {
                    {p.points[0], p.points[1]}, {p.points[2], p.points[3]},
                    {p.points[4], p.points[5]}, {p.points[6], p.points[7]}
                };
                for (int t_i = 0; t_i < 16; ++t_i) {
                    float t0 = t_i / 16.0f, t1 = (t_i + 1) / 16.0f;
                    auto bezpt = [&](float t) {
                        float u = 1 - t;
                        return cv::Point(
                            static_cast<int>(u*u*u*ctrl[0].x + 3*u*u*t*ctrl[1].x + 3*u*t*t*ctrl[2].x + t*t*t*ctrl[3].x),
                            static_cast<int>(u*u*u*ctrl[0].y + 3*u*u*t*ctrl[1].y + 3*u*t*t*ctrl[2].y + t*t*t*ctrl[3].y));
                    };
                    cv::line(img, bezpt(t0), bezpt(t1), color,
                             std::max(1, static_cast<int>(p.thickness)));
                }
            }
            break;
        default:
            break;
        }
    }
    return img;
}

static void save_scene(const lumina::Scene& scene, const std::string& path) {
    auto ext = std::filesystem::path(path).extension().string();
    if (ext == ".png" || ext == ".jpg" || ext == ".jpeg") {
        cv::Mat img = rasterize_scene(scene);
        cv::imwrite(path, img);
    } else {
        lumina::SvgWriter::save(scene, path);
    }
    spdlog::info("Saved: {}", path);
}

static void print_usage(const char* prog) {
    fmt::print(
        "Lumina — High-Quality Primitive Art Generator\n\n"
        "Usage: {} <style> <input> [options]\n\n"
        "Styles (algorithmic):\n"
        "  ascii       ASCII/Unicode character art\n"
        "  manga       Manga style (cel-shading + screentone + ink outlines)\n\n"
        "Neural mode:\n"
        "  neural      Neural network rendering\n\n"
        "Options:\n"
        "  -o <path>         Output file: .svg or .png/.jpg (default: output.svg)\n"
        "  --charset <name>  Glyph set: basic, extended, braille, blocks (default: extended)\n"
        "  --color           Use original image colors (default: on)\n"
        "  --no-color        Use synthetic palette\n"
        "  --orient          Use edge orientation (default: on)\n"
        "  --no-orient       Disable orientation-based selection\n"
        "  --block-min <n>   Minimum block size in pixels (default: 4)\n"
        "  --variance <f>    Variance threshold for quadtree split (default: 10.0)\n"
        "  --fixed-grid      Disable quadtree, use fixed block_size grid\n"
        "  --depth <f>       Vignette depth factor (default: 2.2, 0=off)\n"
        "  --invert          Invert brightness (for light backgrounds)\n"
        "  --ink-thickness <f> Base ink thickness for manga outlines (default: 2.5)\n\n"
        "Neural options:\n"
        "  --mode <m>        Rendering mode: algorithmic, single, mixed, chargrid, manga (default: mixed)\n"
        "  --style <s>       Style for single mode (default: ascii)\n"
        "  --styles <s,...>  Comma-separated styles for mixed mode\n"
        "  --models <dir>    Models directory (default: models/)\n"
        "  --target-size <n> Model I/O size (default: 128)\n",
        prog);
}

static lumina::StylePtr make_style(const std::string& name) {
    if (name == "ascii")    return std::make_unique<lumina::AsciiStyle>();
    if (name == "manga")    return std::make_unique<lumina::MangaStyle>();
    return nullptr;
}

static std::vector<std::string> split_csv(const std::string& s) {
    std::vector<std::string> result;
    std::string token;
    for (char ch : s) {
        if (ch == ',') {
            if (!token.empty()) result.push_back(token);
            token.clear();
        } else {
            token += ch;
        }
    }
    if (!token.empty()) result.push_back(token);
    return result;
}

static int run_neural(int argc, char** argv) {
    if (argc < 3) {
        spdlog::error("Usage: {} neural <image> [neural options]", argv[0]);
        return 1;
    }

    std::string input_path = argv[2];
    std::string output_path = "output.svg";
    std::string mode_str = "mixed";
    std::string single_style = "ascii";
    std::vector<std::string> styles;
    std::string models_dir = "models/";
    int target_size = 128;

    for (int i = 3; i < argc; i++) {
        std::string arg = argv[i];
        if (arg == "-o" && i + 1 < argc)             output_path = argv[++i];
        else if (arg == "--mode" && i + 1 < argc)    mode_str = argv[++i];
        else if (arg == "--style" && i + 1 < argc)   single_style = argv[++i];
        else if (arg == "--styles" && i + 1 < argc)  styles = split_csv(argv[++i]);
        else if (arg == "--models" && i + 1 < argc)  models_dir = argv[++i];
        else if (arg == "--target-size" && i + 1 < argc) target_size = std::stoi(argv[++i]);
        else {
            spdlog::error("Unknown neural option: {}", arg);
            return 1;
        }
    }

    lumina::Mode mode = lumina::Mode::Mixed;
    if (mode_str == "algorithmic") mode = lumina::Mode::Algorithmic;
    else if (mode_str == "single") mode = lumina::Mode::SingleStyle;
    else if (mode_str == "mixed")  mode = lumina::Mode::Mixed;
    else if (mode_str == "chargrid") mode = lumina::Mode::CharGrid;
    else if (mode_str == "manga") mode = lumina::Mode::Manga;

    spdlog::info("Neural mode: {}, models: {}", mode_str, models_dir);

    lumina::Coordinator coordinator(models_dir);
    coordinator.set_mode(mode);

    lumina::CoordinatorConfig cfg;
    cfg.target_size = target_size;
    if (mode == lumina::Mode::SingleStyle) {
        cfg.styles = {single_style};
    } else {
        cfg.styles = styles;
    }

    // For manga neural + raster output, skip Scene entirely
    auto out_ext = std::filesystem::path(output_path).extension().string();
    bool raster_out = (out_ext == ".png" || out_ext == ".jpg" || out_ext == ".jpeg");
    if (mode == lumina::Mode::Manga && raster_out && coordinator.has_manga()) {
        cv::Mat image = cv::imread(input_path);
        auto result = coordinator.render_manga_raster(image);
        cv::imwrite(output_path, result);
        spdlog::info("Saved manga raster: {} ({}x{})", output_path, result.cols, result.rows);
        return 0;
    }

    auto scene = coordinator.render(input_path, cfg);
    spdlog::info("Generated {} primitives (style: {})",
                 scene.primitives.size(), scene.style_name);

    save_scene(scene, output_path);

    return 0;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        print_usage(argv[0]);
        return 1;
    }

    std::string style_name = argv[1];

    // Neural mode dispatch
    if (style_name == "neural") {
        return run_neural(argc, argv);
    }

    std::string input_path = argv[2];
    std::string output_path = "output.svg";

    lumina::RenderConfig config;

    // Parse options
    for (int i = 3; i < argc; i++) {
        std::string arg = argv[i];
        if (arg == "-o" && i + 1 < argc)         output_path = argv[++i];
        else if (arg == "--charset" && i + 1 < argc) config.charset = argv[++i];
        else if (arg == "--color")                config.use_original_color = true;
        else if (arg == "--no-color")             config.use_original_color = false;
        else if (arg == "--orient")               config.use_orientation = true;
        else if (arg == "--no-orient")            config.use_orientation = false;
        else if (arg == "--block-min" && i + 1 < argc) config.min_block_size = std::stoi(argv[++i]);
        else if (arg == "--variance" && i + 1 < argc)  config.variance_threshold = std::stof(argv[++i]);
        else if (arg == "--fixed-grid") config.fixed_grid = true;
        else if (arg == "--depth" && i + 1 < argc)     config.depth_factor = std::stof(argv[++i]);
        else if (arg == "--invert")              config.invert_brightness = true;
        else if (arg == "--ink-thickness" && i + 1 < argc) config.ink_thickness = std::stof(argv[++i]);
        else {
            spdlog::error("Unknown option: {}", arg);
            print_usage(argv[0]);
            return 1;
        }
    }

    // Load image
    spdlog::info("Loading: {}", input_path);
    lumina::ImageAnalyzer analyzer(input_path);
    if (!analyzer.valid()) {
        spdlog::error("Cannot open image: {}", input_path);
        return 1;
    }
    spdlog::info("Image: {}x{}", analyzer.width(), analyzer.height());

    // Analyze
    auto maps = analyzer.analyze();
    spdlog::info("Analysis complete");

    // Select style
    auto style = make_style(style_name);
    if (!style) {
        spdlog::error("Unknown style: {} (available: ascii, manga, neural)",
                       style_name);
        return 1;
    }

    auto scene = style->generate(maps, config);
    spdlog::info("Generated {} primitives (style: {})", scene.primitives.size(), scene.style_name);

    save_scene(scene, output_path);

    return 0;
}
