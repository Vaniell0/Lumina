cmake_minimum_required(VERSION 3.24)
project(Lumina VERSION 0.2.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# ── Dependencies ─────────────────────────────────────────────────
find_package(OpenCV REQUIRED)
find_package(spdlog REQUIRED)
find_package(fmt REQUIRED)
find_package(nlohmann_json REQUIRED)

# ── Core library ─────────────────────────────────────────────────
add_library(lumina STATIC
    src/analyzer.cpp
    src/svg_writer.cpp
    src/styles/ascii.cpp
    src/styles/manga.cpp
    src/neural/tensor.cpp
    src/neural/ops.cpp
    src/neural/model.cpp
    src/compositor.cpp
    src/coordinator.cpp
)

# Use CMAKE_CURRENT_SOURCE_DIR (not CMAKE_SOURCE_DIR) so it works as subdir
target_include_directories(lumina PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

target_link_libraries(lumina PUBLIC
    ${OpenCV_LIBS}
    spdlog::spdlog
    fmt::fmt
)

# Alias for use with add_subdirectory: lumina::lumina
add_library(lumina::lumina ALIAS lumina)

# ── Shared library with C ABI ────────────────────────────────────
add_library(lumina-shared SHARED
    src/lumina_capi.cpp
)

target_compile_definitions(lumina-shared PRIVATE LUMINA_BUILD_SHARED)
target_link_libraries(lumina-shared PRIVATE lumina nlohmann_json::nlohmann_json)

set_target_properties(lumina-shared PROPERTIES
    OUTPUT_NAME lumina
    VERSION     ${PROJECT_VERSION}
    SOVERSION   0
)

# ── CLI application (only when built standalone) ─────────────────
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    add_executable(lumina_cli src/main.cpp)
    target_link_libraries(lumina_cli PRIVATE lumina)
    message(STATUS "Lumina v${PROJECT_VERSION} → ./lumina_cli <style> <image> [options]")
endif()

# ── Install ──────────────────────────────────────────────────────
include(CMakePackageConfigHelpers)

install(TARGETS lumina lumina-shared
    EXPORT lumina-targets
    LIBRARY DESTINATION lib
    ARCHIVE DESTINATION lib
    RUNTIME DESTINATION bin
    INCLUDES DESTINATION include
)

install(DIRECTORY include/lumina DESTINATION include)

install(EXPORT lumina-targets
    FILE LuminaTargets.cmake
    NAMESPACE lumina::
    DESTINATION lib/cmake/Lumina
)

write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/LuminaConfigVersion.cmake"
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMajorVersion
)

file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/LuminaConfig.cmake"
    "include(CMakeFindDependencyMacro)\n"
    "find_dependency(OpenCV)\n"
    "find_dependency(spdlog)\n"
    "find_dependency(fmt)\n"
    "include(\"\${CMAKE_CURRENT_LIST_DIR}/LuminaTargets.cmake\")\n"
)

install(FILES
    "${CMAKE_CURRENT_BINARY_DIR}/LuminaConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/LuminaConfigVersion.cmake"
    DESTINATION lib/cmake/Lumina
)
