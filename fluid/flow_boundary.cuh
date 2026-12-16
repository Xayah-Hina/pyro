#ifndef PYRO_FLUID_FLOW_BOUNDARY_CUH
#define PYRO_FLUID_FLOW_BOUNDARY_CUH
#include "../grid/boundary.cuh"

namespace pyro {
    enum struct FlowCondition : unsigned char { SlipWall, NormalVelocity, PressureDirichlet, PressureNeumann, PressureRobin };

    struct FlowFace {
        FlowCondition kind = FlowCondition::NormalVelocity;
        float a            = 1.f;
        float b            = 0.f;

        constexpr bool is_wall() const { return kind == FlowCondition::SlipWall; }
        constexpr bool fixes_normal_velocity() const { return is_wall() || kind == FlowCondition::NormalVelocity; }

        __host__ __device__ static constexpr float normal_sign(Side side) { return side == Side::Low ? -1.f : 1.f; }

        __host__ __device__ static constexpr unsigned bit(Axis axis, Side side) { return 1u << (2 * static_cast<int>(axis) + static_cast<int>(side)); }
    };

    using FlowConditions = BoundaryValues<FlowFace>;
}
#endif
