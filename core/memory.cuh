#ifndef PYRO_CORE_MEMORY_CUH
#define PYRO_CORE_MEMORY_CUH
#include <cstddef>
#include <cuda/buffer>
#include <cuda/memory_pool>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
namespace pyro {
    struct FP16 {
        using Element = unsigned short;
        using Value   = float;
        static cudaChannelFormatDesc channel_desc() { return cudaCreateChannelDescHalf(); }
        __device__ static Value decode(Element bits) { return __half2float(__ushort_as_half(bits)); }
        __device__ static Element encode(Value value) { return __half_as_ushort(__float2half_rn(value)); }
    };
    struct FP16x4 {
        using Element = ushort4;
        using Value   = float4;
        static cudaChannelFormatDesc channel_desc() { return cudaCreateChannelDescHalf4(); }
        __device__ static Value decode(Element bits) { return {FP16::decode(bits.x), FP16::decode(bits.y), FP16::decode(bits.z), FP16::decode(bits.w)}; }
        __device__ static Element encode(Value value) { return {FP16::encode(value.x), FP16::encode(value.y), FP16::encode(value.z), FP16::encode(value.w)}; }
    };
    struct FP32 {
        using Element = float;
        using Value   = float;
        static cudaChannelFormatDesc channel_desc() { return cudaCreateChannelDesc<float>(); }
        __device__ static Value decode(Element value) { return value; }
        __device__ static Element encode(Value value) { return value; }
    };
    struct FP32x4 {
        using Element = float4;
        using Value   = float4;
        static cudaChannelFormatDesc channel_desc() { return cudaCreateChannelDesc<float4>(); }
        __device__ static Value decode(Element value) { return value; }
        __device__ static Element encode(Value value) { return value; }
    };

    template <typename Format>
    struct Linear {
        using Element = typename Format::Element;
        using Value   = typename Format::Value;

        using Address = Element*;

        cuda::buffer<Element, cuda::mr::device_accessible> buffer;

        Linear(int3 extent, cuda::stream_ref stream, cuda::device_memory_pool& pool)
            : buffer(cuda::make_buffer<Element>(stream, pool.as_ref(), static_cast<std::size_t>(extent.x) * extent.y * extent.z, cuda::no_init)) {}
        Linear(const Linear&)                = delete;
        Linear& operator=(const Linear&)     = delete;
        Linear(Linear&&) noexcept            = default;
        Linear& operator=(Linear&&) noexcept = default;

        __device__ static Value load(const Element* data, int3 local, int3 extent) { return Format::decode(data[(static_cast<std::size_t>(local.z) * extent.y + local.y) * extent.x + local.x]); }
        __device__ static void store(Element* data, int3 local, int3 extent, Value value) { data[(static_cast<std::size_t>(local.z) * extent.y + local.y) * extent.x + local.x] = Format::encode(value); }
    };

    template <typename Format>
    struct Array {
        using Element = typename Format::Element;
        using Value   = typename Format::Value;

        using Address = cudaSurfaceObject_t;

        cudaArray_t array{};
        cudaSurfaceObject_t surface{};
        cudaTextureObject_t texture{};

        explicit Array(int3 extent);
        ~Array();
        Array(const Array&)            = delete;
        Array& operator=(const Array&) = delete;
        Array(Array&& other) noexcept;
        Array& operator=(Array&& other) noexcept;

        __device__ static Value load(cudaSurfaceObject_t surface, int3 local, int3) { return Format::decode(surf3Dread<Element>(surface, local.x * static_cast<int>(sizeof(Element)), local.y, local.z)); }
        __device__ static void store(cudaSurfaceObject_t surface, int3 local, int3, Value value) { surf3Dwrite(Format::encode(value), surface, local.x * static_cast<int>(sizeof(Element)), local.y, local.z); }
    };

}
#endif
