#ifndef PYRO_SOLVER_GRID_PRESETS_CUH
#define PYRO_SOLVER_GRID_PRESETS_CUH
#include "grid.cuh"

namespace pyro {
    template <int size>
    struct UnitGrid {
        static constexpr int3 resolution{size, size, size};
        static constexpr float3 origin{0.f, 0.f, 0.f};
        static constexpr float3 spacing{1.f / size, 1.f / size, 1.f / size};
    };

    template <int size>
    struct CenteredUnitGrid {
        static constexpr int3 resolution = UnitGrid<size>::resolution;
        static constexpr float3 spacing  = UnitGrid<size>::spacing;
        static constexpr float3 origin{-.5f, 0.f, -.5f};
    };
}
#endif
