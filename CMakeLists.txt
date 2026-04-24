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

option(LUMINA_WITH_VULKAN "Build Vulkan/Kompute GPU inference backend" ON)
if(LUMINA_WITH_VULKAN)
    find_package(Vulkan REQUIRED)
    find_package(kompute CONFIG REQUIRED)
    find_program(GLSLC_EXECUTABLE glslc REQUIRED)
    message(STATUS "Vulkan: ${Vulkan_VERSION} (${Vulkan_LIBRARIES})")
    message(STATUS "Kompute: found (CMake config)")
    message(STATUS "glslc: ${GLSLC_EXECUTABLE}")
endif()

# ── Compile GLSL compute shaders to SPIR-V ───────────────────────
if(LUMINA_WITH_VULKAN)
    set(LUMINA_SHADER_SRC_DIR  ${CMAKE_CURRENT_SOURCE_DIR}/src/neural/vulkan/shaders)
    set(LUMINA_SHADER_BIN_DIR  ${CMAKE_CURRENT_BINARY_DIR}/shaders)
    file(MAKE_DIRECTORY ${LUMINA_SHADER_BIN_DIR})

    set(LUMINA_SHADERS
        conv2d conv1x1 dwconv3x3 batchnorm relu maxpool2x2 upsample2x add
        sigmoid tanh multiply scale_channel global_avg_pool linear group_norm
        preprocess_6ch)
    set(LUMINA_SPV_FILES)
    foreach(shader ${LUMINA_SHADERS})
        set(src "${LUMINA_SHADER_SRC_DIR}/${shader}.comp")
        set(bin "${LUMINA_SHADER_BIN_DIR}/${shader}.spv")
        add_custom_command(
            OUTPUT  ${bin}
            COMMAND ${GLSLC_EXECUTABLE} -O --target-env=vulkan1.2 ${src} -o ${bin}
            DEPENDS ${src}
            COMMENT "GLSL→SPIR-V: ${shader}.comp"
            VERBATIM
        )
        list(APPEND LUMINA_SPV_FILES ${bin})
    endforeach()
    add_custom_target(lumina_shaders ALL DEPENDS ${LUMINA_SPV_FILES})
endif()

# ── Core library ─────────────────────────────────────────────────
set(LUMINA_SOURCES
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
if(LUMINA_WITH_VULKAN)
    list(APPEND LUMINA_SOURCES
        src/neural/vulkan/context.cpp
        src/neural/vulkan/vtensor.cpp
        src/neural/vulkan/conv2d.cpp
        src/neural/vulkan/ops.cpp
    )
endif()

add_library(lumina STATIC ${LUMINA_SOURCES})
if(LUMINA_WITH_VULKAN)
    add_dependencies(lumina lumina_shaders)
    target_compile_definitions(lumina PUBLIC LUMINA_WITH_VULKAN=1)
    target_compile_definitions(lumina PRIVATE
        LUMINA_SHADER_DIR="${LUMINA_SHADER_BIN_DIR}")
    target_link_libraries(lumina PUBLIC Vulkan::Vulkan kompute::kompute)
endif()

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

    if(LUMINA_WITH_VULKAN)
        add_executable(test_vulkan_conv2d tests/test_vulkan_conv2d.cpp)
        target_link_libraries(test_vulkan_conv2d PRIVATE lumina)

        add_executable(test_vulkan_ops tests/test_vulkan_ops.cpp)
        target_link_libraries(test_vulkan_ops PRIVATE lumina)
    endif()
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
