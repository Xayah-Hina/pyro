#ifndef PYRO_SOLVER_FLUID_INTEGRATION_CUH
#define PYRO_SOLVER_FLUID_INTEGRATION_CUH
#include "types.cuh"
#include <cuda_runtime.h>

namespace pyro {
    struct StageCoefficients {
        float input_fraction, output_fraction, blend, scale;

        __device__ float update(float initial, float current, float increment) const { return fmaf(scale, increment, fmaf(blend, current - initial, initial)); }

        static constexpr int count(Integration integrator) { return integrator == Integration::Euler ? 1 : integrator == Integration::SspRK3 ? 3 : 2; }

        static constexpr StageCoefficients at(Integration integrator, int i) {
            if (integrator == Integration::Midpoint) return i == 0 ? StageCoefficients{0, .5f, 0, .5f} : StageCoefficients{.5f, 1, 0, 1};
            if (integrator == Integration::SspRK2) return i == 0 ? StageCoefficients{0, 1, 0, 1} : StageCoefficients{1, 1, .5f, .5f};
            if (integrator == Integration::SspRK3) {
                if (i == 0) return {0, 1, 0, 1};
                if (i == 1) return {1, .5f, .25f, .25f};
                return {.5f, 1, 2.f / 3.f, 2.f / 3.f};
            }
            return {0, 1, 0, 1};
        }
    };
}
#endif
