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
# Pyro Executable
# ============================================================================
find_package(CUDAToolkit 13 REQUIRED)
add_executable(pyro)
target_sources(pyro PRIVATE
        main.cu
        core/memory.cuh
        core/memory.cu
        core/fft.cuh
        core/fft.cu
        core/reduction.cuh
        grid/grid.cuh
        grid/field.cuh
        grid/vector_field.cuh
        grid/boundary.cuh
        grid/boundary.cu
        numerics/interpolation.cuh
        numerics/sampling.cuh
        numerics/difference.cuh
        numerics/operators.cuh
        numerics/transfer.cuh
        numerics/intergrid.cuh
        numerics/trajectory.cuh
        numerics/poisson.cuh
        numerics/periodic_poisson.cuh
        numerics/relaxation.cuh
        numerics/mean.cuh
        numerics/krylov.cuh
        numerics/multigrid.cuh
        fluid/flow_boundary.cuh
        fluid/advection_boundary.cuh
        fluid/advection.cuh
        fluid/projection_boundary.cuh
        fluid/projection.cuh
        fluid/state.cuh
        fluid/step.cuh
        fluid/diagnostics.cuh)
target_link_libraries(pyro PRIVATE CUDA::cudart CUDA::cufft)

if (WIN32)
    target_compile_options(pyro PRIVATE
            "$<$<COMPILE_LANGUAGE:CXX>:/W4;/permissive-;/Zc:preprocessor>"
            "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:preprocessor>"
    )
    target_compile_definitions(pyro PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
    configure_file("${CUDAToolkit_BIN_DIR}/x64/cudart64_${CUDAToolkit_VERSION_MAJOR}.dll" "${PROJECT_BINARY_DIR}" COPYONLY)
    configure_file("${CUDAToolkit_BIN_DIR}/x64/cufft64_12.dll" "${PROJECT_BINARY_DIR}" COPYONLY)
endif ()
