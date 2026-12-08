# ============================================================================
# Project
# ============================================================================
cmake_minimum_required(VERSION 4.5)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS VERSION)
file(STRINGS "${CMAKE_CURRENT_LIST_DIR}/VERSION" pyro_version LIMIT_COUNT 1)
project(PYRO VERSION "${pyro_version}" LANGUAGES CXX CUDA)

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
        grid/grid.cuh
        grid/field.cuh
        grid/field.cu)
target_link_libraries(pyro PRIVATE CUDA::cudart)

if (WIN32)
    target_compile_options(pyro PRIVATE
            "$<$<COMPILE_LANGUAGE:CXX>:/W4;/permissive-;/Zc:preprocessor>"
            "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:preprocessor>"
    )
    target_compile_definitions(pyro PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
    configure_file("${CUDAToolkit_BIN_DIR}/x64/cudart64_${CUDAToolkit_VERSION_MAJOR}.dll" "${PROJECT_BINARY_DIR}" COPYONLY)
endif ()
