#ifndef PYRO_CORE_MEMORY_CUH
#define PYRO_CORE_MEMORY_CUH
#include <cstddef>
#include <cuda/buffer>
#include <cuda/memory_pool>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <type_traits>

namespace pyro {
    enum struct Storage { Linear, Aligned32, Aligned128, Array };

    struct FP16 {
        using Element = unsigned short;
        using Value   = float;
        static cudaChannelFormatDesc channel_desc() { return cudaCreateChannelDescHalf(); }
        __device__ static Value decode(Element bits) { return __half2float(__ushort_as_half(bits)); }
        __device__ static Element encode(Value value) { return __half_as_ushort(__float2half_rn(value)); }
    };

    struct FP16x2 {
        using Element = ushort2;
        using Value   = float2;
        static cudaChannelFormatDesc channel_desc() { return cudaCreateChannelDescHalf2(); }
        __device__ static Value decode(Element bits) { return {FP16::decode(bits.x), FP16::decode(bits.y)}; }
        __device__ static Element encode(Value value) { return {FP16::encode(value.x), FP16::encode(value.y)}; }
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

    struct FP32x2 {
        using Element = float2;
        using Value   = float2;
        static cudaChannelFormatDesc channel_desc() { return cudaCreateChannelDesc<float2>(); }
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

    template <typename Format, int row_stride, int slice_stride, bool writable>
    struct LinearView {
        using Element = typename Format::Element;
        using Value   = typename Format::Value;
        static constexpr int stride_x = 1;
        static constexpr int stride_y = row_stride;
        static constexpr int stride_z = slice_stride;

        std::conditional_t<writable, Element*, const Element*> data;

        __host__ __device__ static constexpr int offset(int3 local) { return local.x + local.y * stride_y + local.z * stride_z; }
        __device__ Value load(int index) const { return Format::decode(data[index]); }
        __device__ Value load(int3 local) const { return load(offset(local)); }
        __device__ void store(int index, Value value) const requires writable { data[index] = Format::encode(value); }
        __device__ void store(int3 local, Value value) const requires writable { store(offset(local), value); }
    };

    template <typename Format, int nx, int ny, int nz, int alignment = 0, int anchor_x = 0>
    struct Linear {
        using Element = typename Format::Element;
        using Value   = typename Format::Value;

        static constexpr int3 extent{nx, ny, nz};
        static constexpr int group_size            = alignment == 0 ? 1 : alignment / static_cast<int>(sizeof(Element));
        static constexpr int stride_x              = 1;
        static constexpr int stride_y              = ((nx + group_size - 1) / group_size) * group_size;
        static constexpr int stride_z              = stride_y * ny;
        static constexpr int prefix                = (group_size - anchor_x % group_size) % group_size;
        static constexpr std::size_t element_count = static_cast<std::size_t>(stride_z) * nz + prefix;
        static constexpr std::size_t byte_count    = element_count * sizeof(Element);

        using ReadView  = LinearView<Format, stride_y, stride_z, false>;
        using WriteView = LinearView<Format, stride_y, stride_z, true>;

        cuda::buffer<Element, cuda::mr::device_accessible> buffer;

        Linear(cuda::stream_ref stream, cuda::device_memory_pool& pool)
            : buffer(cuda::make_buffer<Element>(stream, pool.as_ref(), element_count, cuda::no_init)) {}
        Linear(const Linear&)                = delete;
        Linear& operator=(const Linear&)     = delete;
        Linear(Linear&&) noexcept            = default;
        Linear& operator=(Linear&&) noexcept = default;

        ReadView read_view() const noexcept { return {buffer.data() + prefix}; }
        WriteView write_view() noexcept { return {buffer.data() + prefix}; }
    };

    template <typename Format, bool writable>
    struct SurfaceView {
        using Element = typename Format::Element;
        using Value   = typename Format::Value;

        cudaSurfaceObject_t surface;

        __device__ Value load(int3 local) const { return Format::decode(surf3Dread<Element>(surface, local.x * static_cast<int>(sizeof(Element)), local.y, local.z)); }
        __device__ void store(int3 local, Value value) const requires writable { surf3Dwrite(Format::encode(value), surface, local.x * static_cast<int>(sizeof(Element)), local.y, local.z); }
    };

    template <typename Format>
    struct Array {
        using Element   = typename Format::Element;
        using Value     = typename Format::Value;
        using ReadView  = SurfaceView<Format, false>;
        using WriteView = SurfaceView<Format, true>;

        cudaArray_t array{};
        cudaSurfaceObject_t surface{};

        explicit Array(int3 extent);
        ~Array();
        Array(const Array&)            = delete;
        Array& operator=(const Array&) = delete;
        Array(Array&& other) noexcept;
        Array& operator=(Array&& other) noexcept;

        ReadView read_view() const noexcept { return {surface}; }
        WriteView write_view() noexcept { return {surface}; }
    };

    struct Texture {
        cudaTextureObject_t texture{};

        Texture(cudaArray_t array, const cudaTextureDesc& descriptor);
        ~Texture();
        Texture(const Texture&)            = delete;
        Texture& operator=(const Texture&) = delete;
        Texture(Texture&& other) noexcept;
        Texture& operator=(Texture&& other) noexcept;
    };
}
#endif
