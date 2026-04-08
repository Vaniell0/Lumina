/*
 * Lumina C API — stable ABI for FFI / cross-language portability.
 *
 * Use from Ruby (Fiddle), Python (ctypes), or any language with C FFI.
 * All returned strings must be freed with lumina_free_string().
 */

#ifndef LUMINA_CAPI_H
#define LUMINA_CAPI_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32) || defined(_WIN64)
#   ifdef LUMINA_BUILD_SHARED
#       define LUMINA_EXPORT __declspec(dllexport)
#   else
#       define LUMINA_EXPORT __declspec(dllimport)
#   endif
#else
#   define LUMINA_EXPORT __attribute__((visibility("default")))
#endif

/* ── Library info ──────────────────────────────────────────────────── */

LUMINA_EXPORT const char* lumina_version(void);

/* ── Style enumeration ─────────────────────────────────────────────── */

/* Returns a JSON array of available style names.
 * Must be freed with lumina_free_string(). */
LUMINA_EXPORT char* lumina_list_styles(void);

/* ── Rendering ─────────────────────────────────────────────────────── */

/* Render an image to SVG.
 *
 * @param image_path  Path to input image (PNG, JPG, etc.)
 * @param style       Style name ("ascii","mosaic","stipple","hatching","contour","voronoi")
 * @param config_json JSON config overrides, e.g.:
 *                    {"charset":"extended","min_block_size":6,"variance_threshold":10.0,
 *                     "depth_factor":0.1,"use_original_color":true,"use_orientation":true,
 *                     "invert_brightness":false}
 *                    Pass NULL or "{}" for defaults.
 * @return SVG string (UTF-8). NULL on error. Free with lumina_free_string().
 */
LUMINA_EXPORT char* lumina_render_svg(const char* image_path,
                                       const char* style,
                                       const char* config_json);

/* ── Memory ────────────────────────────────────────────────────────── */

LUMINA_EXPORT void lumina_free_string(char* str);

#ifdef __cplusplus
}
#endif

#endif /* LUMINA_CAPI_H */