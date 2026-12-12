#ifndef PYRO_NUMERICS_SAMPLING_CUH
#define PYRO_NUMERICS_SAMPLING_CUH
#include "interpolation.cuh"
#include "../grid/boundary.cuh"
#include "../grid/field.cuh"
#include <cuda/std/array>
#include <cuda_runtime.h>
#include <type_traits>

namespace pyro {
    template <Filter filter, bool interior_fast_path = true>
    struct Sampler {
        using Line = Interpolation<filter>;
        static constexpr int lower = Line::lower;
        static constexpr int upper = Line::upper;

        template <typename Lattice>
        __device__ static float3 grid_to_index(float3 point) {
            using X = FieldAxis<Lattice, Axis::X>;
            using Y = FieldAxis<Lattice, Axis::Y>;
            using Z = FieldAxis<Lattice, Axis::Z>;
            if constexpr (X::periodic) if (point.x < 0.f || point.x >= X::length) point.x = X::wrap(point.x);
            if constexpr (Y::periodic) if (point.y < 0.f || point.y >= Y::length) point.y = Y::wrap(point.y);
            if constexpr (Z::periodic) if (point.z < 0.f || point.z >= Z::length) point.z = Z::wrap(point.z);
            return Lattice::Domain::template grid_to_index<Lattice::location>(point);
        }

        template <typename View>
        __device__ static auto sample(View field, float3 point) {
            using Lattice = typename View::Lattice;
            if constexpr (std::is_void_v<Lattice>) {
                return float3{sample(field.x, point), sample(field.y, point), sample(field.z, point)};
            } else {
                const Stencil stencil{grid_to_index<Lattice>(point), Lattice::active_box.extent};
                return stencil.evaluate([&](int3 index) { return field.load(index); });
            }
        }

        template <typename View, typename T, typename Values = BoundaryValues<T>>
            requires (!std::is_void_v<typename View::Lattice>)
        __device__ static auto sample(View field, float3 point, const Boundary<T>& boundary, const Values& values) {
            using Lattice = typename View::Lattice;
            constexpr auto extent = Lattice::active_box.extent;
            const Stencil stencil{grid_to_index<Lattice>(point), extent};
            if constexpr (interior_fast_path) {
                if (stencil.interior(extent)) return stencil.evaluate([&](int3 index) { return field.load(index); });
            }
            return stencil.evaluate([&](int3 index) { return boundary.load(field, index, values); });
        }

        template <typename View, typename Values = BoundaryValues<float>>
            requires std::is_void_v<typename View::Lattice>
        __device__ static float3 sample(View field, float3 point, const cuda::std::array<Boundary<float>, 3>& boundaries, const cuda::std::array<Values, 3>& values) {
            return {sample(field.x, point, boundaries[0], values[0]),
                    sample(field.y, point, boundaries[1], values[1]),
                    sample(field.z, point, boundaries[2], values[2])};
        }

        template <typename View>
        __device__ static auto sample_clamped(View field, float3 point) {
            using Lattice = typename View::Lattice;
            if constexpr (std::is_void_v<Lattice>) {
                return float3{sample_clamped(field.x, point), sample_clamped(field.y, point), sample_clamped(field.z, point)};
            } else {
                constexpr auto box = Lattice::storage_box;
                constexpr auto lo  = box.first;
                constexpr int3 hi{lo.x + box.extent.x - 1, lo.y + box.extent.y - 1, lo.z + box.extent.z - 1};
                const auto p = Lattice::Domain::template grid_to_index<Lattice::location>(point);
                const float3 clamped{fminf(fmaxf(p.x, lo.x), hi.x), fminf(fmaxf(p.y, lo.y), hi.y), fminf(fmaxf(p.z, lo.z), hi.z)};
                const Stencil stencil{clamped, Lattice::active_box.extent};
                return stencil.evaluate([&](int3 index) {
                    return field.load(max(lo.x, min(index.x, hi.x)), max(lo.y, min(index.y, hi.y)), max(lo.z, min(index.z, hi.z)));
                });
            }
        }

    private:
        struct Stencil {
            Line x, y, z;

            __device__ Stencil(float3 p, int3 n)
                : x(p.x, n.x > 1 && p.x == n.x - 1),
                  y(p.y, n.y > 1 && p.y == n.y - 1),
                  z(p.z, n.z > 1 && p.z == n.z - 1) {}

            __device__ bool interior(int3 n) const {
                return x.base >= lower && x.base < n.x - upper
                    && y.base >= lower && y.base < n.y - upper
                    && z.base >= lower && z.base < n.z - upper;
            }

            template <typename Load>
            __device__ auto evaluate(const Load& load) const {
                return z([&](int k) {
                    return y([&](int j) {
                        return x([&](int i) { return load(int3{i, j, k}); });
                    });
                });
            }
        };
    };

    enum struct TextureAddress : unsigned char { Clamp, Ghost, Wrap };

    template <typename Lattice, TextureAddress address>
    concept TextureLattice = Lattice::layout == Storage::Array
                          && (address != TextureAddress::Wrap || (Lattice::periodic != PeriodicAxes::None && Lattice::storage_box.size() == Lattice::active_box.size()));

    template <typename Field, TextureAddress address = TextureAddress::Clamp>
        requires (TextureLattice<typename Field::ReadView::Lattice, address> || TextureLattice<typename Field::X, address>)
    struct TextureSampler {
        static constexpr bool planar = requires { typename Field::X; };

        static cudaTextureDesc descriptor() {
            if constexpr (planar) {
                return TextureSampler<typename Field::X, address>::descriptor();
            } else {
                using Lattice = typename Field::ReadView::Lattice;
                cudaTextureDesc desc{};
                desc.normalizedCoords = address == TextureAddress::Wrap;
                desc.filterMode       = cudaFilterModeLinear;
                desc.readMode         = cudaReadModeElementType;
                for (int axis = 0; axis < 3; ++axis) {
                    const bool periodic = (static_cast<int>(Lattice::periodic) & (1 << axis)) != 0;
                    desc.addressMode[axis] = desc.normalizedCoords && periodic ? cudaAddressModeWrap : cudaAddressModeClamp;
                }
                return desc;
            }
        }

        __device__ static auto sample(cudaTextureObject_t texture, float3 point) requires (!planar) {
            using Lattice = typename Field::ReadView::Lattice;
            constexpr auto box = Lattice::storage_box;
            float3 index;
            if constexpr (address == TextureAddress::Ghost) index = Sampler<Filter::Trilinear>::template grid_to_index<Lattice>(point);
            else index = Lattice::Domain::template grid_to_index<Lattice::location>(point);
            const auto local = box.local_index(index);
            float3 texel{local.x + .5f, local.y + .5f, local.z + .5f};
            if constexpr (address == TextureAddress::Wrap) {
                texel.x *= 1.f / box.extent.x;
                texel.y *= 1.f / box.extent.y;
                texel.z *= 1.f / box.extent.z;
            }
            const auto value = tex3D<typename Lattice::Value>(texture, texel.x, texel.y, texel.z);
            if constexpr (requires { typename Field::Packed; }) return float3{value.x, value.y, value.z};
            else return value;
        }

        __device__ static float3 sample(const cuda::std::array<cudaTextureObject_t, 3>& textures, float3 point) requires planar {
            return {TextureSampler<typename Field::X, address>::sample(textures[0], point),
                    TextureSampler<typename Field::Y, address>::sample(textures[1], point),
                    TextureSampler<typename Field::Z, address>::sample(textures[2], point)};
        }
    };
}
#endif
