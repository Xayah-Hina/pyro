#ifndef PYRO_GRID_FIELD_CUH
#define PYRO_GRID_FIELD_CUH
#include "grid.cuh"
#include <concepts>
#include <cstddef>
#include <cuda/buffer>
#include <cuda/memory_pool>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <type_traits>
#include <utility>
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
    struct StorageBox {
        int3 first, extent;
        constexpr std::size_t size() const { return static_cast<std::size_t>(extent.x) * extent.y * extent.z; }
        __host__ __device__ constexpr int3 local_index(int3 index) const { return {index.x - first.x, index.y - first.y, index.z - first.z}; }
        __host__ __device__ constexpr std::size_t linear_index(int3 index) const {
            const auto p = local_index(index);
            return (static_cast<std::size_t>(p.z) * extent.y + p.y) * extent.x + p.x;
        }
    };
    template <typename Format>
    struct Linear {
        cuda::buffer<typename Format::Element, cuda::mr::device_accessible> buffer;
        Linear(std::size_t count, cuda::stream_ref stream, cuda::device_memory_pool& pool)
            : buffer(cuda::make_buffer<typename Format::Element>(stream, pool.as_ref(), count, cuda::no_init)) {}
        Linear(const Linear&)                = delete;
        Linear& operator=(const Linear&)     = delete;
        Linear(Linear&&) noexcept            = default;
        Linear& operator=(Linear&&) noexcept = default;
        static constexpr std::size_t allocation_shape(StorageBox box) { return box.size(); }
        const typename Format::Element* read_access() const& { return buffer.data(); }
        auto read_access() const&& = delete;
        typename Format::Element* write_access() & { return buffer.data(); }
    };
    struct ArrayReadAccess {
        cudaSurfaceObject_t surface;
        cudaTextureObject_t texture;
    };
    template <typename Format>
    struct Array {
        cudaArray_t array{};
        cudaSurfaceObject_t surface{};
        cudaTextureObject_t texture{};
        explicit Array(int3 extent);
        ~Array();
        Array(const Array&)            = delete;
        Array& operator=(const Array&) = delete;
        Array(Array&& other) noexcept;
        Array& operator=(Array&& other) noexcept;
        static constexpr int3 allocation_shape(StorageBox box) { return box.extent; }
        ArrayReadAccess read_access() const& { return {surface, texture}; }
        auto read_access() const&& = delete;
        cudaSurfaceObject_t write_access() & { return surface; }
    };
    template <typename Format, Location site, typename Access>
    struct FieldView {
        Grid grid;
        StorageBox box;
        Access access;
    };
    template <typename Format, Location site, template <typename> typename Storage>
    struct Field {
        using AllocationShape = decltype(Storage<Format>::allocation_shape(StorageBox{}));
        Grid grid;
        StorageBox box;
        Storage<Format> storage;
        template <typename... Args>
            requires std::constructible_from<Storage<Format>, AllocationShape, Args...>
        explicit Field(Grid domain, Args&&... args)
            : Field(domain, StorageBox{{}, domain.extent<site>()}, std::forward<Args>(args)...) {}
        template <typename... Args>
            requires std::constructible_from<Storage<Format>, AllocationShape, Args...>
        Field(Grid domain, StorageBox bounds, Args&&... args)
            : grid(domain),
              box(bounds),
              storage(Storage<Format>::allocation_shape(bounds), std::forward<Args>(args)...) {}
        auto read_view() const& { return FieldView<Format, site, decltype(storage.read_access())>{grid, box, storage.read_access()}; }
        auto read_view() const&& = delete;
        auto write_view() & { return FieldView<Format, site, decltype(storage.write_access())>{grid, box, storage.write_access()}; }
    };
    template <typename Format, Location site>
    __device__ typename Format::Value load(const FieldView<Format, site, const typename Format::Element*>& view, int3 index) {
        return Format::decode(view.access[view.box.linear_index(index)]);
    }
    template <typename Format, Location site>
    __device__ typename Format::Value load(const FieldView<Format, site, ArrayReadAccess>& view, int3 index) {
        using Element = typename Format::Element;
        const auto p  = view.box.local_index(index);
        return Format::decode(surf3Dread<Element>(view.access.surface, p.x * static_cast<int>(sizeof(Element)), p.y, p.z));
    }
    template <typename Format, Location site>
    __device__ void store(const FieldView<Format, site, typename Format::Element*>& view, int3 index, typename Format::Value value) {
        view.access[view.box.linear_index(index)] = Format::encode(value);
    }
    template <typename Format, Location site>
    __device__ void store(const FieldView<Format, site, cudaSurfaceObject_t>& view, int3 index, typename Format::Value value) {
        const auto p = view.box.local_index(index);
        surf3Dwrite(Format::encode(value), view.access, p.x * static_cast<int>(sizeof(typename Format::Element)), p.y, p.z);
    }
    enum struct Filter { Nearest, Trilinear };
    __device__ inline float interpolate(float a, float b, float t) { return (1.f - t) * a + t * b; }
    __device__ inline float4 interpolate(float4 a, float4 b, float t) { return {interpolate(a.x, b.x, t), interpolate(a.y, b.y, t), interpolate(a.z, b.z, t), interpolate(a.w, b.w, t)}; }
    template <Filter filter = Filter::Trilinear, typename Format, Location site, typename Access>
        requires (std::is_same_v<Access, const typename Format::Element*> || std::is_same_v<Access, ArrayReadAccess>)
    __device__ typename Format::Value sample_clamped(const FieldView<Format, site, Access>& view, float3 position) {
        const auto p     = view.grid.template world_to_index<site>(position);
        const auto first = view.box.first;
        const auto n     = view.box.extent;
        const int3 last{first.x + (n.x - 1), first.y + (n.y - 1), first.z + (n.z - 1)};
        if constexpr (filter == Filter::Nearest) {
            const auto nearest_index = [](float coordinate, int lower, int upper) {
                if (!(coordinate > __int2float_rd(lower))) return lower;
                if (coordinate >= __int2float_ru(upper)) return upper;
                const int base = __float2int_rd(coordinate);
                return base + (coordinate - base >= .5f);
            };
            return load(view, {nearest_index(p.x, first.x, last.x), nearest_index(p.y, first.y, last.y), nearest_index(p.z, first.z, last.z)});
        } else {
            const float x = fminf(fmaxf(p.x, static_cast<float>(first.x)), static_cast<float>(last.x));
            const float y = fminf(fmaxf(p.y, static_cast<float>(first.y)), static_cast<float>(last.y));
            const float z = fminf(fmaxf(p.z, static_cast<float>(first.z)), static_cast<float>(last.z));
            const int3 lo{__float2int_rd(x), __float2int_rd(y), __float2int_rd(z)};
            const int3 hi{lo.x + (lo.x < last.x), lo.y + (lo.y < last.y), lo.z + (lo.z < last.z)};
            const auto slice = [&](int k) {
                const auto a = interpolate(load(view, {lo.x, lo.y, k}), load(view, {hi.x, lo.y, k}), x - lo.x);
                const auto b = interpolate(load(view, {lo.x, hi.y, k}), load(view, {hi.x, hi.y, k}), x - lo.x);
                return interpolate(a, b, y - lo.y);
            };
            return interpolate(slice(lo.z), slice(hi.z), z - lo.z);
        }
    }
    template <typename Format, Location site>
    __device__ typename Format::Value sample_texture_trilinear_clamped(const FieldView<Format, site, ArrayReadAccess>& view, float3 position) {
        const auto p     = view.grid.template world_to_index<site>(position);
        const auto first = view.box.first;
        return tex3D<typename Format::Value>(view.access.texture, (p.x - first.x) + .5f, (p.y - first.y) + .5f, (p.z - first.z) + .5f);
    }
}
#endif
