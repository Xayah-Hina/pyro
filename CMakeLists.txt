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
# Shared CUDA implementation
# ============================================================================
find_package(CUDAToolkit 13 REQUIRED)
add_library(pyro_core STATIC)
target_sources(pyro_core PRIVATE
        core/types.cuh
        core/memory.cuh
        core/memory.cu
        core/fft.cuh
        core/fft.cu
        core/reduction.cuh
        core/timing.cuh
        grid/types.cuh
        grid/control_volume.cuh
        grid/grid.cuh
        grid/presets.cuh
        grid/field.cuh
        grid/vector_field.cuh
        grid/boundary.cuh
        grid/boundary.cu
        numerics/types.cuh
        numerics/interpolation.cuh
        numerics/sampling.cuh
        numerics/difference.cuh
        numerics/operators.cuh
        numerics/transfer.cuh
        numerics/intergrid.cuh
        numerics/reconstruction.cuh
        numerics/trajectory.cuh
        numerics/linear_solver.cuh
        numerics/helmholtz.cuh
        numerics/poisson.cuh
        numerics/periodic_poisson.cuh
        numerics/relaxation.cuh
        numerics/mean.cuh
        numerics/krylov.cuh
        numerics/multigrid.cuh
        fluid/types.cuh
        fluid/flow_boundary.cuh
        fluid/advection_boundary.cuh
        fluid/advection.cuh
        fluid/source.cuh
        fluid/flux.cuh
        fluid/momentum.cuh
        fluid/time_step.cuh
        fluid/diffusion.cuh
        fluid/integration.cuh
        fluid/force.cuh
        fluid/buoyancy.cuh
        fluid/dissipation.cuh
        fluid/confinement.cuh
        fluid/projection_boundary.cuh
        fluid/projection.cuh
        fluid/execution_status.cuh
        fluid/step_workspace.cuh
        fluid/state.cuh
        fluid/step.cuh
        fluid/diagnostics.cuh)
target_link_libraries(pyro_core PUBLIC CUDA::cudart CUDA::cufft)

add_library(pyro_solver STATIC
        solver/config.cuh
        solver/specializations.cuh
        solver/simulation.cuh
        solver/simulation.cu)
target_link_libraries(pyro_solver PUBLIC pyro_core)
set_source_files_properties(solver/simulation.cu PROPERTIES COMPILE_OPTIONS --split-compile=12)

if (WIN32)
    target_compile_options(pyro_core PUBLIC
            "$<$<COMPILE_LANGUAGE:CXX>:/W4;/permissive-;/Zc:preprocessor>"
            "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:preprocessor;-Xcompiler=/bigobj>"
    )
    target_compile_definitions(pyro_core PUBLIC NOMINMAX WIN32_LEAN_AND_MEAN)
    configure_file("${CUDAToolkit_BIN_DIR}/x64/cudart64_${CUDAToolkit_VERSION_MAJOR}.dll" "${PROJECT_BINARY_DIR}" COPYONLY)
    configure_file("${CUDAToolkit_BIN_DIR}/x64/cufft64_12.dll" "${PROJECT_BINARY_DIR}" COPYONLY)
endif ()

# ============================================================================
# Windows visualization
# ============================================================================
option(PYRO_BUILD_APP "Build the Windows USD reader and visualization" ${WIN32})
if (WIN32 AND PYRO_BUILD_APP)
    include(cmake/openusd.cmake)
    add_library(pyro_usd STATIC usd/scene.cpp)
    target_sources(pyro_usd PUBLIC FILE_SET CXX_MODULES FILES usd/scene.ixx)
    target_compile_options(pyro_usd PRIVATE /permissive- /Zc:preprocessor)
    target_compile_definitions(pyro_usd PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
    target_link_libraries(pyro_usd PRIVATE OpenUSD::Core)

    find_package(Vulkan 1.4 REQUIRED)
    find_program(SLANGC slangc REQUIRED HINTS "$ENV{VULKAN_SDK}/Bin")
    set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}")

    add_library(vulkan_module STATIC)
    target_sources(vulkan_module PUBLIC FILE_SET CXX_MODULES
            BASE_DIRS "${Vulkan_INCLUDE_DIR}/vulkan"
            FILES "${Vulkan_INCLUDE_DIR}/vulkan/vulkan.cppm")
    target_compile_definitions(vulkan_module PUBLIC VK_USE_PLATFORM_WIN32_KHR WIN32_LEAN_AND_MEAN NOMINMAX
            VULKAN_HPP_NO_STRUCT_CONSTRUCTORS VULKAN_HPP_CXX_MODULE_EXPERIMENTAL_WARNING)
    target_compile_options(vulkan_module PUBLIC /permissive- /Zc:preprocessor)
    target_link_libraries(vulkan_module PUBLIC Vulkan::Vulkan)

    add_library(app_cuda STATIC
            app/cuda_volume.cuh
            app/cuda_volume.cu)
    target_link_libraries(app_cuda PRIVATE pyro_core)

    add_library(app_common STATIC)
    target_sources(app_common PUBLIC FILE_SET CXX_MODULES FILES
            app/device.ixx
            app/volume.ixx
            app/renderer.ixx)
    target_link_libraries(app_common PUBLIC vulkan_module pyro_solver pyro_usd PRIVATE app_cuda)
    set_target_properties(vulkan_module pyro_usd app_cuda app_common PROPERTIES
            ARCHIVE_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/app")

    function(add_compute_shader target source entry)
        set(output "${PROJECT_BINARY_DIR}/${entry}.spv")
        add_custom_command(OUTPUT "${output}"
                COMMAND "${SLANGC}" "${CMAKE_CURRENT_SOURCE_DIR}/${source}"
                -target spirv -profile spirv_1_5 -entry ${entry} -stage compute -O3 -o "${output}"
                DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/${source}" VERBATIM)
        target_sources(${target} PRIVATE "${output}")
    endfunction()

    add_compute_shader(app_common app/shaders/volume.slang light)
    add_compute_shader(app_common app/shaders/volume.slang volume)

    add_executable(headless app/headless.cpp)
    target_sources(headless PRIVATE FILE_SET CXX_MODULES FILES app/headless.ixx)
    target_link_libraries(headless PRIVATE app_common windowscodecs ole32)

    add_executable(editor WIN32 app/editor.cpp)
    add_compute_shader(editor app/shaders/hud.slang hud)
    target_sources(editor PRIVATE FILE_SET CXX_MODULES FILES app/editor.ixx app/hud.ixx)
    target_compile_definitions(editor PRIVATE UNICODE _UNICODE)
    target_link_libraries(editor PRIVATE app_common user32 dwrite dwmapi gdi32)
    target_link_options(editor PRIVATE /ENTRY:wmainCRTStartup)
endif ()
