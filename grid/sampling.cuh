#ifndef PYRO_GRID_SAMPLING_CUH
#define PYRO_GRID_SAMPLING_CUH
#include "field.cuh"
#include <cuda_runtime.h>

namespace pyro {
    enum struct Filter { Nearest, Trilinear };

    template <typename Field>
    struct Sampler {
        using Domain = typename Field::Domain;
        using Value  = typename Field::Value;

        template <Filter filter = Filter::Trilinear>
        __device__ static Value sample_clamped(typename Field::ReadView src, float3 point) {
            constexpr auto bounds = Field::storage_box;
            const auto p          = Domain::template grid_to_index<Field::location>(point);
            constexpr auto first  = bounds.first;
            constexpr auto n      = bounds.extent;
            constexpr int3 last{first.x + (n.x - 1), first.y + (n.y - 1), first.z + (n.z - 1)};
            if constexpr (filter == Filter::Nearest) {
                const auto nearest_index = [](float coordinate, int lower, int upper) {
                    if (!(coordinate > __int2float_rd(lower))) return lower;
                    if (coordinate >= __int2float_ru(upper)) return upper;
                    const int base = __float2int_rd(coordinate);
                    return base + (coordinate - base >= .5f);
                };
                return src.load({nearest_index(p.x, first.x, last.x), nearest_index(p.y, first.y, last.y), nearest_index(p.z, first.z, last.z)});
            } else {
                const float x = fminf(fmaxf(p.x, static_cast<float>(first.x)), static_cast<float>(last.x));
                const float y = fminf(fmaxf(p.y, static_cast<float>(first.y)), static_cast<float>(last.y));
                const float z = fminf(fmaxf(p.z, static_cast<float>(first.z)), static_cast<float>(last.z));
                const int3 lo{__float2int_rd(x), __float2int_rd(y), __float2int_rd(z)};
                const int3 hi{lo.x + (lo.x < last.x), lo.y + (lo.y < last.y), lo.z + (lo.z < last.z)};
                const auto slice = [&](int k) {
                    const auto a = interpolate(src.load({lo.x, lo.y, k}), src.load({hi.x, lo.y, k}), x - lo.x);
                    const auto b = interpolate(src.load({lo.x, hi.y, k}), src.load({hi.x, hi.y, k}), x - lo.x);
                    return interpolate(a, b, y - lo.y);
                };
                return interpolate(slice(lo.z), slice(hi.z), z - lo.z);
            }
        }

        __device__ static Value sample_texture_trilinear_clamped(cudaTextureObject_t texture, float3 point)
            requires (Field::layout == Storage::Array) {
            constexpr auto bounds = Field::storage_box;
            const auto local      = bounds.local_index(Domain::template grid_to_index<Field::location>(point));
            return tex3D<Value>(texture, local.x + .5f, local.y + .5f, local.z + .5f);
        }

    private:
        __device__ static float interpolate(float a, float b, float t) { return (1.f - t) * a + t * b; }
        __device__ static float2 interpolate(float2 a, float2 b, float t) {
            return {interpolate(a.x, b.x, t), interpolate(a.y, b.y, t)};
        }
        __device__ static float4 interpolate(float4 a, float4 b, float t) {
            return {interpolate(a.x, b.x, t), interpolate(a.y, b.y, t), interpolate(a.z, b.z, t), interpolate(a.w, b.w, t)};
        }
    };
}
#endif
