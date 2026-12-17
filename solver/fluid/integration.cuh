#ifndef PYRO_SOLVER_FLUID_INTEGRATION_CUH
#define PYRO_SOLVER_FLUID_INTEGRATION_CUH
#include "types.cuh"
#include <cuda_runtime.h>

namespace pyro {
    struct Stage {
        float input, output, blend, scale;

        __device__ float update(float initial, float current, float increment) const { return fmaf(scale, increment, fmaf(blend, current - initial, initial)); }

        static constexpr int count(Integration method) { return method == Integration::Euler ? 1 : method == Integration::SspRK3 ? 3 : 2; }

        static constexpr Stage at(Integration method, int i) {
            if (method == Integration::Midpoint) return i == 0 ? Stage{0, .5f, 0, .5f} : Stage{.5f, 1, 0, 1};
            if (method == Integration::SspRK2) return i == 0 ? Stage{0, 1, 0, 1} : Stage{1, 1, .5f, .5f};
            if (method == Integration::SspRK3) {
                if (i == 0) return {0, 1, 0, 1};
                if (i == 1) return {1, .5f, .25f, .25f};
                return {.5f, 1, 2.f / 3.f, 2.f / 3.f};
            }
            return {0, 1, 0, 1};
        }
    };

    struct StepTime {
        double start;
        float dt;

        double at(float fraction) const { return start + fraction * dt; }
    };

    struct StageInput {
        StepTime time;
        Stage scheme;
        int index, base, input, output;
        bool last;

        float dt() const { return scheme.scale * time.dt; }
    };
}
#endif
