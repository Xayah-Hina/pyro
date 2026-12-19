#ifndef PYRO_SOLVER_NUMERICS_SAMPLING_CUH
#define PYRO_SOLVER_NUMERICS_SAMPLING_CUH
#include "solver/grid/boundary.cuh"
#include "solver/grid/field.cuh"
#include "solver/grid/types.cuh"
#include "types.cuh"
#include <cfloat>
#include <cuda/std/array>
#include <cuda/std/bit>
#include <cuda_runtime.h>
#include <type_traits>

namespace pyro {
    template <Filter filter>
    struct Interpolation {
        static constexpr int lower = filter == Filter::CatmullRom || filter == Filter::MonotoneCubic ? 1 : 0;
        static constexpr int upper = filter == Filter::Nearest ? 0 : lower + 1;

        int base;
        float4 weights{};

        __device__ explicit Interpolation(float coordinate, bool left_interval) {
            base = __float2int_rd(coordinate);
            if constexpr (filter == Filter::Nearest) {
                base += coordinate - base >= .5f;
            } else {
                base -= left_interval;
                const float t = coordinate - base;
                const float s = 1.f - t;
                if constexpr (filter == Filter::Trilinear) weights = {s, t, 0.f, 0.f};
                if constexpr (filter == Filter::CatmullRom) {
                    const float p = .5f * s * t;
                    weights       = {-p * s, s + p * (2.f - 3.f * t), t + p * (3.f * t - 1.f), -p * t};
                }
                if constexpr (filter == Filter::MonotoneCubic) {
                    const float h = t * t * (3.f - 2.f * t);
                    weights       = {t * s * s, 1.f - h, h, -s * t * t};
                }
            }
        }

        template <typename Read>
        __device__ auto operator()(const Read& read) const {
            if constexpr (filter == Filter::Nearest) {
                return read(base);
            } else {
                constexpr int channels = sizeof(read(base)) / sizeof(float);
                cuda::std::array<float, channels> result;
                if constexpr (filter == Filter::Trilinear) {
                    const auto a = cuda::std::bit_cast<cuda::std::array<float, channels>>(read(base));
                    const auto b = cuda::std::bit_cast<cuda::std::array<float, channels>>(read(base + 1));
#pragma unroll
                    for (int c = 0; c < channels; ++c) result[c] = weights.x * a[c] + weights.y * b[c];
                } else {
                    const auto a = cuda::std::bit_cast<cuda::std::array<float, channels>>(read(base - 1));
                    const auto b = cuda::std::bit_cast<cuda::std::array<float, channels>>(read(base));
                    const auto c = cuda::std::bit_cast<cuda::std::array<float, channels>>(read(base + 1));
                    const auto d = cuda::std::bit_cast<cuda::std::array<float, channels>>(read(base + 2));
#pragma unroll
                    for (int n = 0; n < channels; ++n) {
                        const float value = weights.y * b[n] + weights.z * c[n];
                        if constexpr (filter == Filter::CatmullRom) result[n] = value + (weights.x * a[n] + weights.w * d[n]);
                        else {
                            const float delta = c[n] - b[n];
                            const float left  = slope(b[n] - a[n], delta);
                            const float right = slope(delta, d[n] - c[n]);
                            const float cubic = value + (weights.x * left + weights.w * right);
                            result[n]         = fminf(fmaxf(cubic, fminf(b[n], c[n])), fmaxf(b[n], c[n]));
                        }
                    }
                }
                return cuda::std::bit_cast<decltype(read(base))>(result);
            }
        }

    private:
        __device__ static float slope(float left, float right) {
            if (left == 0.f || right == 0.f || (left < 0.f) != (right < 0.f)) return 0.f;
            const float lo = fminf(fabsf(left), fabsf(right));
            const float hi = fmaxf(fabsf(left), fabsf(right));
            return copysignf(lo / (.5f + .5f * (lo / hi)), left);
        }
    };

    template <typename T>
    struct SampleBounds {
        T minimum, maximum;
        T linear{};
    };

    template <Filter filter, bool interior_fast_path>
    struct Sampler {
        static constexpr int lower = Interpolation<filter>::lower;
        static constexpr int upper = Interpolation<filter>::upper;

        template <typename View>
        __device__ static auto sample(View field, float3 point) {
            if constexpr (std::is_void_v<typename View::Lattice>) {
                return float3{sample(field.x, point), sample(field.y, point), sample(field.z, point)};
            } else {
                const Stencil stencil{View::Lattice::Domain::template grid_to_index<View::Lattice::location>(point), View::Lattice::active_box.extent};
                return stencil.evaluate([&](int3 index) { return field.load(index); });
            }
        }

        template <typename View, typename T, typename Values>
            requires (!std::is_void_v<typename View::Lattice>)
        __device__ static auto sample(View field, float3 point, const Boundary<T>& boundary, const Values& values) {
            constexpr auto extent = View::Lattice::active_box.extent;
            const Stencil stencil{View::Lattice::Domain::template grid_to_index<View::Lattice::location>(point), extent};
            if constexpr (interior_fast_path) {
                if (stencil.interior(extent)) return stencil.evaluate([&](int3 index) { return field.load(index); });
            }
            return stencil.evaluate([&](int3 index) { return boundary.load(field, index, values); });
        }

        template <typename View, typename Values>
            requires std::is_void_v<typename View::Lattice>
        __device__ static float3 sample(View field, float3 point, const cuda::std::array<Boundary<float>, 3>& boundaries, const cuda::std::array<Values, 3>& values) {
            return {sample(field.x, point, boundaries[0], values[0]), sample(field.y, point, boundaries[1], values[1]), sample(field.z, point, boundaries[2], values[2])};
        }

        template <bool reconstruct, Axis axis, typename View, typename Rules>
            requires (filter == Filter::Trilinear)
        __device__ static auto neighborhood(View field, float3 point, const Rules& rules) {
            if constexpr (std::is_void_v<typename View::Lattice>) {
                const auto x = neighborhood<reconstruct, Axis::X>(field.x, point, rules);
                const auto y = neighborhood<reconstruct, Axis::Y>(field.y, point, rules);
                const auto z = neighborhood<reconstruct, Axis::Z>(field.z, point, rules);
                return SampleBounds<float3>{{x.minimum, y.minimum, z.minimum}, {x.maximum, y.maximum, z.maximum}, {x.linear, y.linear, z.linear}};
            } else {
                constexpr int channels = field_channels<typename View::FieldType>;
                constexpr auto n       = View::Lattice::active_box.extent;
                const Stencil stencil{View::Lattice::Domain::template grid_to_index<View::Lattice::location>(point), n};
                cuda::std::array<float, channels> low, high;
#pragma unroll
                for (int c = 0; c < channels; ++c) {
                    low[c]  = FLT_MAX;
                    high[c] = -FLT_MAX;
                }

                const auto read = [&](int3 index) {
                    const auto value = [&] {
                        if constexpr (interior_fast_path)
                            if (stencil.interior(n)) return field.load(index);
                        return rules.template load<axis>(field, index, nullptr);
                    }();
                    const auto data = cuda::std::bit_cast<cuda::std::array<float, channels>>(value);
#pragma unroll
                    for (int c = 0; c < channels; ++c) {
                        low[c]  = fminf(low[c], data[c]);
                        high[c] = fmaxf(high[c], data[c]);
                    }
                    return value;
                };

                typename View::FieldType::Value linear{};
                if constexpr (reconstruct) linear = stencil.evaluate(read);
                else {
#pragma unroll
                    for (int i = 0; i < 8; ++i) read({stencil.x.base + (i & 1), stencil.y.base + ((i >> 1) & 1), stencil.z.base + (i >> 2)});
                }
                return SampleBounds<typename View::FieldType::Value>{cuda::std::bit_cast<typename View::FieldType::Value>(low), cuda::std::bit_cast<typename View::FieldType::Value>(high), linear};
            }
        }

        template <typename View>
        __device__ static auto sample_clamped(View field, float3 point) {
            if constexpr (std::is_void_v<typename View::Lattice>) {
                return float3{sample_clamped(field.x, point), sample_clamped(field.y, point), sample_clamped(field.z, point)};
            } else {
                constexpr auto box = View::Lattice::storage_box;
                constexpr auto lo  = box.first;
                constexpr int3 hi{lo.x + box.extent.x - 1, lo.y + box.extent.y - 1, lo.z + box.extent.z - 1};
                const auto p = View::Lattice::Domain::template grid_to_index<View::Lattice::location>(point);
                const float3 clamped{fminf(fmaxf(p.x, lo.x), hi.x), fminf(fmaxf(p.y, lo.y), hi.y), fminf(fmaxf(p.z, lo.z), hi.z)};
                const Stencil stencil{clamped, View::Lattice::active_box.extent};
                return stencil.evaluate([&](int3 index) { return field.load(max(lo.x, min(index.x, hi.x)), max(lo.y, min(index.y, hi.y)), max(lo.z, min(index.z, hi.z))); });
            }
        }

        struct Stencil {
            Interpolation<filter> x, y, z;

            __device__ Stencil(float3 p, int3 n)
                : x(p.x, n.x > 1 && p.x == n.x - 1),
                  y(p.y, n.y > 1 && p.y == n.y - 1),
                  z(p.z, n.z > 1 && p.z == n.z - 1) {}

            __device__ bool interior(int3 n) const { return x.base >= lower && x.base < n.x - upper && y.base >= lower && y.base < n.y - upper && z.base >= lower && z.base < n.z - upper; }

            template <typename Load>
            __device__ auto evaluate(const Load& load) const {
                return z([&](int k) { return y([&](int j) { return x([&](int i) { return load(int3{i, j, k}); }); }); });
            }
        };
    };

    template <typename Field>
        requires (Field::layout == Storage::Array)
    struct TextureSampler {
        static constexpr bool planar = requires { Field::vector_layout; } && !Field::is_packed;

        static cudaTextureDesc descriptor() {
            cudaTextureDesc desc{};
            desc.filterMode = cudaFilterModeLinear;
            desc.readMode   = cudaReadModeElementType;
            for (auto& mode : desc.addressMode) mode = cudaAddressModeClamp;
            return desc;
        }

        __device__ static auto sample(cudaTextureObject_t texture, float3 point)
            requires (!planar)
        {
            using Lattice      = typename Field::ReadView::Lattice;
            constexpr auto box = Lattice::storage_box;
            const auto index   = Lattice::Domain::template grid_to_index<Lattice::location>(point);
            const auto local   = box.local_index(index);
            const float3 texel{local.x + .5f, local.y + .5f, local.z + .5f};
            const auto value = tex3D<typename Lattice::Value>(texture, texel.x, texel.y, texel.z);
            if constexpr (Field::is_packed) return float3{value.x, value.y, value.z};
            else return value;
        }

        __device__ static float3 sample(const cuda::std::array<cudaTextureObject_t, 3>& textures, float3 point)
            requires planar
        {
            return {TextureSampler<typename Field::X>::sample(textures[0], point), TextureSampler<typename Field::Y>::sample(textures[1], point), TextureSampler<typename Field::Z>::sample(textures[2], point)};
        }
    };
}
#endif
