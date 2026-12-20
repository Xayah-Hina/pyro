#ifndef PYRO_SOLVER_NUMERICS_RECONSTRUCTION_CUH
#define PYRO_SOLVER_NUMERICS_RECONSTRUCTION_CUH
#include <cuda_runtime.h>

namespace pyro {
    enum struct Reconstruction : unsigned char { Upwind, Central, Muscl, Ppm, Weno5JS, Weno5Z };
    enum struct Slope : unsigned char { Unlimited, Minmod, Mc, VanLeer, Superbee };

    template <Reconstruction method, Slope limiter>
    struct ReconstructionScheme {
        __device__ static float slope(float a, float b) {
            if constexpr (limiter == Slope::Unlimited) return .5f * (a + b);
            if (a * b <= 0.f) return 0.f;
            const float x = fabsf(a), y = fabsf(b);
            if constexpr (limiter == Slope::Minmod) return copysignf(fminf(x, y), a);
            if constexpr (limiter == Slope::Mc) return copysignf(fminf(.5f * (x + y), 2.f * fminf(x, y)), a);
            if constexpr (limiter == Slope::VanLeer) return 2.f * a * b / (a + b);
            if constexpr (limiter == Slope::Superbee) return copysignf(fmaxf(fminf(2.f * x, y), fminf(x, 2.f * y)), a);
        }

        template <typename Read>
        __device__ static float at(Read read) {
            const float c = read(0);
            if constexpr (method == Reconstruction::Upwind) return c;
            const float d = read(1);
            if constexpr (method == Reconstruction::Central) return .5f * (c + d);
            const float b = read(-1);
            if constexpr (method == Reconstruction::Muscl) return c + .5f * slope(c - b, d - c);
            const float a = read(-2), e = read(2);
            if constexpr (method == Reconstruction::Ppm) {
                const float s = slope(c - b, d - c);
                const float l = .5f * (b + c) + (slope(b - a, c - b) - s) / 6.f;
                const float r = .5f * (c + d) + (s - slope(d - c, e - d)) / 6.f;
                if ((r - c) * (c - l) <= 0.f) return c;
                return fabsf(r - c) > 2.f * fabsf(c - l) ? c + 2.f * (c - l) : r;
            }
            const auto square = [](float x) { return x * x; };
            const auto smooth = [&](float second, float first) { return (13.f / 12.f) * square(second) + .25f * square(first); };
            const float aa = a - c, bb = b - c, dd = d - c, ee = e - c;
            const float b0    = smooth(aa - 2.f * bb, aa - 4.f * bb);
            const float b1    = smooth(bb + dd, bb - dd);
            const float b2    = smooth(ee - 2.f * dd, ee - 4.f * dd);
            const float tau   = fabsf(b0 - b2);
            const auto weight = [&](float v) {
                if constexpr (method == Reconstruction::Weno5JS) return square(1.f / (v + 1.e-6f));
                else return 1.f + square(tau / (v + 1.e-12f));
            };
            const float w0 = weight(b0), w1 = 6.f * weight(b1), w2 = 3.f * weight(b2);
            return c + (w0 * (2.f * aa - 7.f * bb) + w1 * (2.f * dd - bb) + w2 * (5.f * dd - ee)) / (6.f * (w0 + w1 + w2));
        }
    };
}
#endif
