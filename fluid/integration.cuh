#ifndef PYRO_FLUID_INTEGRATION_CUH
#define PYRO_FLUID_INTEGRATION_CUH
#include <cuda_runtime.h>

namespace pyro {
    enum struct Integration : unsigned char { Euler, Midpoint, SspRK2, SspRK3 };
    enum struct Splitting : unsigned char { Lie, Strang };

    struct Budget {
        double mass, low_x, high_x, low_y, high_y, low_z, high_z;

        __host__ __device__ void operator+=(const Budget& b) {
            mass += b.mass;
            low_x += b.low_x;
            high_x += b.high_x;
            low_y += b.low_y;
            high_y += b.high_y;
            low_z += b.low_z;
            high_z += b.high_z;
        }

        double outflow() const { return low_x + high_x + low_y + high_y + low_z + high_z; }
    };

    struct Stage {
        float input, output, blend, scale, weight;

        __device__ float update(float initial, float current, float increment) const { return fmaf(scale, increment, fmaf(blend, current - initial, initial)); }

        static constexpr int count(Integration method) { return method == Integration::Euler ? 1 : method == Integration::SspRK3 ? 3 : 2; }

        static constexpr Stage at(Integration method, int i) {
            if (method == Integration::Midpoint) return i == 0 ? Stage{0, .5f, 0, .5f, 0} : Stage{.5f, 1, 0, 1, 1};
            if (method == Integration::SspRK2) return i == 0 ? Stage{0, 1, 0, 1, .5f} : Stage{1, 1, .5f, .5f, .5f};
            if (method == Integration::SspRK3) {
                if (i == 0) return {0, 1, 0, 1, 1.f / 6.f};
                if (i == 1) return {1, .5f, .25f, .25f, 1.f / 6.f};
                return {.5f, 1, 2.f / 3.f, 2.f / 3.f, 2.f / 3.f};
            }
            return {0, 1, 0, 1, 1};
        }
    };
}
#endif
