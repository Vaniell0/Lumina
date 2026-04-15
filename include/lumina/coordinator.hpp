#pragma once

#include "core.hpp"
#include "compositor.hpp"
#include "neural/model.hpp"

#include <array>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace lumina {

enum class Mode {
    Algorithmic,   // Old path via StyleModule (fallback)
    SingleStyle,   // One neural model on entire image
    Mixed,         // Segmenter + multiple models + compositor
    CharGrid,      // CharGridNet: direct character grid prediction
    Manga,         // MangaModel: manga-style rendering
};

struct CoordinatorConfig {
    int target_size = 128;                              // Model input/output size
    std::vector<std::string> styles;                    // Which styles to use (empty = all)
    float quality = 1.0f;
};

class Coordinator {
public:
    // Load all .lmw models from directory
    explicit Coordinator(const std::filesystem::path& models_dir);

    // Set rendering mode
    void set_mode(Mode mode) { m_mode = mode; }
    Mode mode() const { return m_mode; }

    // Main render entry point
    Scene render(const std::filesystem::path& image_path,
                 const CoordinatorConfig& config = {}) const;

    // Check which models are loaded
    bool has_model(const std::string& style) const;
    bool has_segmenter() const;
    bool has_chargrid() const;
    bool has_manga() const;
    std::vector<std::string> loaded_styles() const;

private:
    Mode m_mode = Mode::Mixed;
    std::filesystem::path m_models_dir;

    std::array<std::unique_ptr<neural::Model>, NUM_STYLES> m_style_models;
    std::unique_ptr<neural::Segmenter> m_segmenter;
    std::unique_ptr<neural::CharGridModel> m_chargrid;
    std::unique_ptr<neural::MangaModel> m_manga;
    std::unique_ptr<neural::MangaModelV2> m_manga_v2;
    std::unique_ptr<neural::MangaModelUnified> m_manga_unified;
    Compositor m_compositor;

    // Prepare input tensor: load image, resize to target_size
    neural::Tensor prepare_input(const cv::Mat& image, int target_size) const;

    // Run single-style neural render
    Scene render_single(const cv::Mat& image,
                        StyleId style,
                        const CoordinatorConfig& config) const;

    // Run mixed-style neural render
    Scene render_mixed(const cv::Mat& image,
                       const CoordinatorConfig& config) const;

    // Run CharGrid neural render
    Scene render_chargrid(const cv::Mat& image,
                          const CoordinatorConfig& config) const;

    // Run Manga neural render
    Scene render_manga(const cv::Mat& image,
                       const CoordinatorConfig& config) const;

public:
    // Direct raster output for neural manga (bypass Scene/primitives)
    cv::Mat render_manga_raster(const cv::Mat& image) const;
};

} // namespace lumina
