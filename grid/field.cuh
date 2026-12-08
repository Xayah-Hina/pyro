#ifndef PYRO_GRID_FIELD_CUH
#define PYRO_GRID_FIELD_CUH
#include "grid.cuh"
#include "../core/memory.cuh"
#include <concepts>
#include <cstddef>
#include <cuda_runtime.h>
#include <utility>
namespace pyro {
    struct StorageBox {
        int3 first, extent;
        __host__ __device__ constexpr std::size_t size() const { return static_cast<std::size_t>(extent.x) * extent.y * extent.z; }
        __host__ __device__ constexpr int3 local_index(int3 index) const { return {index.x - first.x, index.y - first.y, index.z - first.z}; }
    };

    enum struct Filter { Nearest, Trilinear };

    template <typename Format, Location site, template <typename> typename Storage>
    struct Field {
        using Memory = Storage<Format>;
        using Value  = typename Format::Value;
        static constexpr Location location = site;

        Grid grid;
        StorageBox box;
        Memory storage;

        template <typename... Args>
            requires std::constructible_from<Memory, int3, Args...>
        explicit Field(Grid domain, Args&&... args)
            : Field(domain, StorageBox{{}, domain.extent<site>()}, std::forward<Args>(args)...) {}
        template <typename... Args>
            requires std::constructible_from<Memory, int3, Args...>
        Field(Grid domain, StorageBox bounds, Args&&... args)
            : grid(domain), box(bounds), storage(bounds.extent, std::forward<Args>(args)...) {}

        template <Filter filter = Filter::Trilinear, typename Address>
        __device__ static Value sample_clamped(Address data, const Grid& grid, const StorageBox& box, float3 position) {
            const auto load = [&](int3 index) { return Memory::load(data, box.local_index(index), box.extent); };
            const auto p     = grid.world_to_index<site>(position);
            const auto first = box.first;
            const auto n     = box.extent;
            const int3 last{first.x + (n.x - 1), first.y + (n.y - 1), first.z + (n.z - 1)};
            if constexpr (filter == Filter::Nearest) {
                const auto nearest_index = [](float coordinate, int lower, int upper) {
                    if (!(coordinate > __int2float_rd(lower))) return lower;
                    if (coordinate >= __int2float_ru(upper)) return upper;
                    const int base = __float2int_rd(coordinate);
                    return base + (coordinate - base >= .5f);
                };
                return load({nearest_index(p.x, first.x, last.x), nearest_index(p.y, first.y, last.y), nearest_index(p.z, first.z, last.z)});
            } else {
                const float x = fminf(fmaxf(p.x, static_cast<float>(first.x)), static_cast<float>(last.x));
                const float y = fminf(fmaxf(p.y, static_cast<float>(first.y)), static_cast<float>(last.y));
                const float z = fminf(fmaxf(p.z, static_cast<float>(first.z)), static_cast<float>(last.z));
                const int3 lo{__float2int_rd(x), __float2int_rd(y), __float2int_rd(z)};
                const int3 hi{lo.x + (lo.x < last.x), lo.y + (lo.y < last.y), lo.z + (lo.z < last.z)};
                const auto slice = [&](int k) {
                    const auto a = interpolate(load({lo.x, lo.y, k}), load({hi.x, lo.y, k}), x - lo.x);
                    const auto b = interpolate(load({lo.x, hi.y, k}), load({hi.x, hi.y, k}), x - lo.x);
                    return interpolate(a, b, y - lo.y);
                };
                return interpolate(slice(lo.z), slice(hi.z), z - lo.z);
            }
        }

        __device__ static Value sample_texture_trilinear_clamped(cudaTextureObject_t texture, const Grid& grid, const StorageBox& box, float3 position)
            requires std::same_as<Memory, Array<Format>> {
            const auto p     = grid.world_to_index<site>(position);
            const auto first = box.first;
            return tex3D<Value>(texture, (p.x - first.x) + .5f, (p.y - first.y) + .5f, (p.z - first.z) + .5f);
        }

    private:
        __device__ static float interpolate(float a, float b, float t) { return (1.f - t) * a + t * b; }
        __device__ static float4 interpolate(float4 a, float4 b, float t) {
            return {interpolate(a.x, b.x, t), interpolate(a.y, b.y, t), interpolate(a.z, b.z, t), interpolate(a.w, b.w, t)};
        }
    };

}
#endif
