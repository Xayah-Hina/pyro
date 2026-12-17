include_guard(GLOBAL)

include(FetchContent)

block()
    set(BUILD_SHARED_LIBS ON)
    set(CMAKE_CXX_STANDARD 17)
    set(CMAKE_CXX_SCAN_FOR_MODULES OFF)
    set(TBB_TEST OFF)
    set(TBB_STRICT OFF)
    set(TBBMALLOC_BUILD OFF)
    set(TBB_DISABLE_HWLOC_AUTOMATIC_SEARCH ON)
    set(TCM_BUILD OFF)

    FetchContent_Declare(TBB
            URL https://codeload.github.com/uxlfoundation/oneTBB/tar.gz/refs/tags/v2023.2.0
            URL_HASH SHA256=80cb62e62defeee67ea1885a6f72d97ac81404f8fde9cded62fb51524808a30c
            SYSTEM EXCLUDE_FROM_ALL OVERRIDE_FIND_PACKAGE
    )
    FetchContent_MakeAvailable(TBB)
    set_target_properties(tbb PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}"
            LIBRARY_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}"
    )
    target_compile_definitions(tbb INTERFACE __TBB_NO_IMPLICIT_LINKAGE=1)

    set(PXR_FIND_TBB_IN_CONFIG ON)
    set(PXR_BUILD_MONOLITHIC ON)
    set(PXR_ENABLE_PYTHON_SUPPORT OFF)
    foreach (feature IN ITEMS TESTS EXAMPLES TUTORIALS USD_TOOLS IMAGING USD_IMAGING USD_VALIDATION EXEC USDVIEW)
        set(PXR_BUILD_${feature} OFF)
    endforeach ()

    FetchContent_Declare(openusd
            URL https://codeload.github.com/PixarAnimationStudios/OpenUSD/tar.gz/refs/tags/v26.11.1
            URL_HASH SHA256=7670896e224ba18cd3cdb7cb58c149eea71af0d83c1120bc7040c1e581c1a559
            SYSTEM EXCLUDE_FROM_ALL
    )
    FetchContent_MakeAvailable(openusd)

    add_library(OpenUSD::Core ALIAS usd_m)
    target_include_directories(usd_m SYSTEM INTERFACE
            "$<BUILD_INTERFACE:${openusd_SOURCE_DIR}>"
            "$<BUILD_INTERFACE:${openusd_BINARY_DIR}/include>"
    )
    set_target_properties(usd_m PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}"
            LIBRARY_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}"
    )

    set(runtime_dir "${PROJECT_BINARY_DIR}/usd")
    configure_file("${openusd_BINARY_DIR}/usd_plugInfo.json" "${runtime_dir}/plugInfo.json" COPYONLY)
    file(GLOB plugin_manifests RELATIVE "${openusd_BINARY_DIR}/pxr/usd" "${openusd_BINARY_DIR}/pxr/usd/*/plugInfo.json")
    foreach (manifest IN LISTS plugin_manifests)
        cmake_path(GET manifest PARENT_PATH plugin)
        set(resource_dir "${runtime_dir}/${plugin}/resources")
        set(source_dir "${openusd_SOURCE_DIR}/pxr/usd/${plugin}")
        configure_file("${openusd_BINARY_DIR}/pxr/usd/${manifest}" "${resource_dir}/plugInfo.json" COPYONLY)
        file(GLOB resources RELATIVE "${source_dir}" "${source_dir}/generatedSchema.usda" "${source_dir}/shaders/*")
        foreach (resource IN LISTS resources)
            configure_file("${source_dir}/${resource}" "${resource_dir}/${resource}" COPYONLY)
        endforeach ()
    endforeach ()
endblock()
