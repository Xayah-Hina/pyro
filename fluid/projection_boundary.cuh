#ifndef PYRO_FLUID_PROJECTION_BOUNDARY_CUH
#define PYRO_FLUID_PROJECTION_BOUNDARY_CUH
#include "flow_boundary.cuh"
#include "../numerics/transfer.cuh"

namespace pyro {
    enum struct FacePrediction : unsigned char { Reconstruct, Provided };

    template <PeriodicAxes axes>
    struct ProjectionBoundary {
        unsigned fixed{};
        unsigned walls{};
        BoundaryConditions pressure;

        constexpr explicit ProjectionBoundary(const FlowConditions& conditions = {}) {
            const auto face = [&](Axis axis, Side side) -> FaceCondition {
                if (static_cast<int>(axes) & (1 << static_cast<int>(axis))) return {};
                const auto rule = conditions.at(axis, side);
                if (rule.kind == FlowCondition::PressureDirichlet) return {Condition::Dirichlet};
                if (rule.kind == FlowCondition::PressureRobin) return {Condition::Robin, rule.a, rule.b};
                if (rule.kind == FlowCondition::SlipWall) walls |= FlowFace::bit(axis, side);
                if (rule.kind == FlowCondition::NormalVelocity || rule.kind == FlowCondition::SlipWall) fixed |= FlowFace::bit(axis, side);
                return {Condition::Neumann};
            };
            pressure = {face(Axis::X, Side::Low), face(Axis::X, Side::High),
                        face(Axis::Y, Side::Low), face(Axis::Y, Side::High),
                        face(Axis::Z, Side::Low), face(Axis::Z, Side::High)};
        }

        static constexpr BoundaryValues<float> clear_faces(BoundaryValues<float> values, unsigned mask) {
            if constexpr (axes == PeriodicAxes::XYZ) return {};
            if (mask & 1u) values.x_low = 0.f;
            if (mask & 2u) values.x_high = 0.f;
            if (mask & 4u) values.y_low = 0.f;
            if (mask & 8u) values.y_high = 0.f;
            if (mask & 16u) values.z_low = 0.f;
            if (mask & 32u) values.z_high = 0.f;
            return values;
        }

        constexpr BoundaryValues<float> pressure_values(BoundaryValues<float> values) const { return clear_faces(values, fixed); }
        constexpr BoundaryValues<float> velocity_values(BoundaryValues<float> values) const { return clear_faces(values, walls); }

        template <Axis axis, int order, typename Cells>
        __device__ static float predict(Cells cells, int3 face, unsigned fixed, const BoundaryValues<float>& values) {
            using Geometry = FieldAxis<typename Cells::Lattice, axis>;
            constexpr auto site = static_cast<Location>(1 << static_cast<int>(axis));
            if constexpr (Geometry::periodic) {
                return Transfer<order>::template component<axis, site>(cells, face, Boundary<float3>{}, BoundaryValues<float3>{});
            } else {
                const int i = Geometry::component(face);
                if (i > 0 && i < Geometry::length) return Transfer<order>::template component<axis, site>(cells, face);
                const bool high = i != 0;
                const auto side = high ? Side::High : Side::Low;
                if (fixed & (1u << (2 * static_cast<int>(axis) + high))) return (high ? 1.f : -1.f) * values.at(axis, side, face);
                if (high) --Geometry::component(face);
                if constexpr (requires { cells.x; }) return Geometry::component(cells).load(face);
                else {
                    const auto value = cells.load(face);
                    return Geometry::component(value);
                }
            }
        }
    };
}
#endif
