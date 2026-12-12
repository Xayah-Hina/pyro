#ifndef PYRO_NUMERICS_INTERPOLATION_CUH
#define PYRO_NUMERICS_INTERPOLATION_CUH
#include <cuda/std/array>
#include <cuda/std/bit>
#include <cuda_runtime.h>

namespace pyro {
    enum struct Filter : unsigned char { Nearest, Trilinear, CatmullRom, MonotoneCubic };

    template <Filter filter>
    struct Interpolation {
        static constexpr int lower = filter == Filter::CatmullRom || filter == Filter::MonotoneCubic ? 1 : 0;
        static constexpr int upper = filter == Filter::Nearest ? 0 : lower + 1;

        int base;
        float4 weights{};

        __device__ explicit Interpolation(float coordinate, bool left_interval = false) {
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
                    weights = {-p * s, s + p * (2.f - 3.f * t), t + p * (3.f * t - 1.f), -p * t};
                }
                if constexpr (filter == Filter::MonotoneCubic) {
                    const float h = t * t * (3.f - 2.f * t);
                    weights = {t * s * s, 1.f - h, h, -s * t * t};
                }
            }
        }

        template <typename Read>
        __device__ auto operator()(const Read& read) const {
            if constexpr (filter == Filter::Nearest) {
                return read(base);
            } else {
                using Value = decltype(read(base));
                constexpr int channels = sizeof(Value) / sizeof(float);
                using Components = cuda::std::array<float, channels>;
                Components result;
                if constexpr (filter == Filter::Trilinear) {
                    const auto a = cuda::std::bit_cast<Components>(read(base));
                    const auto b = cuda::std::bit_cast<Components>(read(base + 1));
                    #pragma unroll
                    for (int c = 0; c < channels; ++c) result[c] = weights.x * a[c] + weights.y * b[c];
                } else {
                    const auto a = cuda::std::bit_cast<Components>(read(base - 1));
                    const auto b = cuda::std::bit_cast<Components>(read(base));
                    const auto c = cuda::std::bit_cast<Components>(read(base + 1));
                    const auto d = cuda::std::bit_cast<Components>(read(base + 2));
                    #pragma unroll
                    for (int n = 0; n < channels; ++n) {
                        const float value = weights.y * b[n] + weights.z * c[n];
                        if constexpr (filter == Filter::CatmullRom) result[n] = value + (weights.x * a[n] + weights.w * d[n]);
                        else {
                            const float delta = c[n] - b[n];
                            const float left  = slope(b[n] - a[n], delta);
                            const float right = slope(delta, d[n] - c[n]);
                            const float cubic = value + (weights.x * left + weights.w * right);
                            result[n] = fminf(fmaxf(cubic, fminf(b[n], c[n])), fmaxf(b[n], c[n]));
                        }
                    }
                }
                return cuda::std::bit_cast<Value>(result);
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
}
#endif
