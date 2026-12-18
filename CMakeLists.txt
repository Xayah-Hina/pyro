# ============================================================================
# Project
# ============================================================================
cmake_minimum_required(VERSION 4.5)
project(PYRO VERSION 1.0.0 LANGUAGES CXX CUDA)

# ============================================================================
# Project Configuration
# ============================================================================
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)
set(CMAKE_CUDA_ARCHITECTURES 120a-real)
set(CMAKE_CUDA_RUNTIME_LIBRARY Shared)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# ============================================================================
# CUDA solver
# ============================================================================
find_package(CUDAToolkit 13.2 REQUIRED)

add_library(pyro_solver STATIC
        solver/core/types.cuh
        solver/core/block.cuh
        solver/core/memory.cuh
        solver/core/memory.cu
        solver/core/reduction.cuh

        solver/grid/types.cuh
        solver/grid/grid.cuh
        solver/grid/presets.cuh
        solver/grid/field.cuh
        solver/grid/vector_field.cuh
        solver/grid/control_volume.cuh
        solver/grid/boundary.cuh
        solver/grid/boundary.cu

        solver/numerics/types.cuh
        solver/numerics/interpolation.cuh
        solver/numerics/sampling.cuh
        solver/numerics/transfer.cuh
        solver/numerics/reconstruction.cuh
        solver/numerics/difference.cuh
        solver/numerics/differential_operators.cuh

        solver/numerics/linear/solve_control.cuh
        solver/numerics/linear/poisson.cuh
        solver/numerics/linear/helmholtz.cuh
        solver/numerics/linear/mean.cuh
        solver/numerics/linear/relaxation.cuh
        solver/numerics/linear/intergrid.cuh
        solver/numerics/linear/multigrid.cuh
        solver/numerics/linear/krylov.cuh

        solver/fluid/types.cuh
        solver/fluid/integration.cuh
        solver/fluid/flow_boundary.cuh
        solver/fluid/trajectory.cuh
        solver/fluid/advection_boundary.cuh
        solver/fluid/advection.cuh
        solver/fluid/flux.cuh
        solver/fluid/projection_boundary.cuh
        solver/fluid/projection.cuh
        solver/fluid/diffusion.cuh
        solver/fluid/source_region.cuh
        solver/fluid/source.cuh
        solver/fluid/force.cuh
        solver/fluid/buoyancy.cuh
        solver/fluid/confinement.cuh

        solver/step/state.cuh
        solver/step/execution.cuh
        solver/step/time_step.cuh
        solver/step/velocity.cuh
        solver/step/forces.cuh
        solver/step/pressure.cuh
        solver/step/fields.cuh

        solver/setup/config.cuh
        solver/setup/specializations.cuh
        solver/setup/bind.cuh

        solver/step.cuh
        solver/simulation.cuh
        solver/simulation.cu)
target_include_directories(pyro_solver PUBLIC "${PROJECT_SOURCE_DIR}")
target_compile_options(pyro_solver PUBLIC "$<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>")
target_link_libraries(pyro_solver PUBLIC CUDA::cudart)
set_source_files_properties(solver/simulation.cu PROPERTIES COMPILE_OPTIONS --split-compile=12)

if (WIN32)
    target_compile_options(pyro_solver PUBLIC
            "$<$<COMPILE_LANGUAGE:CXX>:/W4;/permissive-;/Zc:preprocessor>"
            "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:preprocessor;-Xcompiler=/bigobj>"
    )
    target_compile_definitions(pyro_solver PUBLIC NOMINMAX WIN32_LEAN_AND_MEAN)
    configure_file("${CUDAToolkit_BIN_DIR}/x64/cudart64_${CUDAToolkit_VERSION_MAJOR}.dll" "${PROJECT_BINARY_DIR}" COPYONLY)
endif ()

# ============================================================================
# Windows visualization
# ============================================================================
option(PYRO_BUILD_APP "Build the Windows USD reader and visualization" ${WIN32})
if (WIN32 AND PYRO_BUILD_APP)
    include(cmake/openusd.cmake)

    add_library(app_scene STATIC app/scene.cpp)
    target_sources(app_scene PUBLIC FILE_SET CXX_MODULES FILES app/scene.ixx)
    target_include_directories(app_scene PRIVATE "${PROJECT_SOURCE_DIR}")
    target_compile_options(app_scene PRIVATE /permissive- /Zc:preprocessor)
    target_compile_definitions(app_scene PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
    target_link_libraries(app_scene PRIVATE OpenUSD::Core)

    find_package(Vulkan 1.4 REQUIRED)
    find_program(SLANGC slangc REQUIRED HINTS "$ENV{VULKAN_SDK}/Bin")

    add_library(vulkan_module STATIC)
    target_sources(vulkan_module PUBLIC FILE_SET CXX_MODULES
            BASE_DIRS "${Vulkan_INCLUDE_DIR}/vulkan"
            FILES "${Vulkan_INCLUDE_DIR}/vulkan/vulkan.cppm")
    target_compile_definitions(vulkan_module PRIVATE VK_USE_PLATFORM_WIN32_KHR WIN32_LEAN_AND_MEAN NOMINMAX
            VULKAN_HPP_NO_STRUCT_CONSTRUCTORS VULKAN_HPP_CXX_MODULE_EXPERIMENTAL_WARNING)
    target_compile_options(vulkan_module PRIVATE /permissive- /Zc:preprocessor)
    target_link_libraries(vulkan_module PUBLIC Vulkan::Vulkan)

    add_library(pyro_app STATIC
            app/cuda_volume.cuh
            app/cuda_volume.cu)
    target_sources(pyro_app PUBLIC FILE_SET CXX_MODULES FILES
            app/solver.ixx
            app/device.ixx
            app/volume.ixx
            app/renderer.ixx)
    target_link_libraries(pyro_app PUBLIC pyro_solver app_scene vulkan_module)
    set_target_properties(vulkan_module app_scene pyro_app PROPERTIES
            ARCHIVE_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/app")

    function(add_compute_shader target source entry)
        set(output "${PROJECT_BINARY_DIR}/${entry}.spv")
        add_custom_command(OUTPUT "${output}"
                COMMAND "${SLANGC}" "${CMAKE_CURRENT_SOURCE_DIR}/${source}"
                -target spirv -profile spirv_1_5 -entry ${entry} -stage compute -O3 -o "${output}"
                DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/${source}" VERBATIM)
        target_sources(${target} PRIVATE "${output}")
    endfunction()

    add_compute_shader(pyro_app app/shaders/volume.slang light)
    add_compute_shader(pyro_app app/shaders/volume.slang volume)

    add_executable(headless app/headless.cpp)
    target_link_libraries(headless PRIVATE pyro_app windowscodecs ole32)

    add_executable(editor WIN32 app/editor.cpp)
    add_compute_shader(editor app/shaders/hud.slang hud)
    target_sources(editor PRIVATE FILE_SET CXX_MODULES FILES app/hud.ixx)
    target_compile_definitions(editor PRIVATE UNICODE _UNICODE)
    target_link_libraries(editor PRIVATE pyro_app user32 dwrite dwmapi gdi32)
    target_link_options(editor PRIVATE /ENTRY:wmainCRTStartup)
endif ()
