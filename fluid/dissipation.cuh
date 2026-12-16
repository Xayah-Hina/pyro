#ifndef PYRO_FLUID_DISSIPATION_CUH
#define PYRO_FLUID_DISSIPATION_CUH
#include <cmath>
#include <cuda_runtime.h>
#include <numbers>

namespace pyro {
    struct Dissipation {
        float rate;

        static constexpr Dissipation half_life(float seconds) { return {std::numbers::ln2_v<float> / seconds}; }

        template <typename Lattice>
        __device__ float derivative(int3, float q) const {
            return -rate * q;
        }

        float factor(float dt) const { return std::exp(-rate * dt); }
    };
}
#endif
