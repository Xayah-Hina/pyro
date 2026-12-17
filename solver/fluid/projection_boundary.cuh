#ifndef PYRO_SOLVER_FLUID_PROJECTION_BOUNDARY_CUH
#define PYRO_SOLVER_FLUID_PROJECTION_BOUNDARY_CUH
#include "flow_boundary.cuh"
#include "solver/numerics/transfer.cuh"

namespace pyro {
    enum struct FacePrediction : unsigned char { Reconstruct, Provided };

    struct ProjectionBoundary : FlowBoundary {
        BoundaryConditions pressure;

        constexpr explicit ProjectionBoundary(const FlowConditions& conditions)
            : FlowBoundary(conditions) {
            const auto face = [&](Axis axis, Side side) -> FaceCondition {
                const auto rule = conditions.at(axis, side);
                if (rule.kind == FlowCondition::PressureDirichlet) return {Condition::Dirichlet};
                if (rule.kind == FlowCondition::PressureRobin) return {Condition::Robin, rule.a, rule.b};
                return {Condition::Neumann};
            };
            pressure = {face(Axis::X, Side::Low), face(Axis::X, Side::High), face(Axis::Y, Side::Low), face(Axis::Y, Side::High), face(Axis::Z, Side::Low), face(Axis::Z, Side::High)};
        }

        constexpr BoundaryValues<float> pressure_values(BoundaryValues<float> values) const { return clear_faces(values, fixed); }

        template <Axis axis, typename Cells>
        __device__ static float predict(Cells cells, int3 face, unsigned fixed, const BoundaryValues<float>& values) {
            using Geometry      = FieldAxis<typename Cells::Lattice, axis>;
            constexpr auto site = static_cast<Location>(1 << static_cast<int>(axis));
            const int i         = Geometry::component(face);
            if (i > 0 && i < Geometry::length) return Transfer<2>::template component<axis, site>(cells, face);
            const bool high = i != 0;
            const auto side = high ? Side::High : Side::Low;
            if (fixed & FlowFace::bit(axis, side)) return FlowFace::normal_sign(side) * values.at(axis, side);
            if (high) --Geometry::component(face);
            if constexpr (!Cells::FieldType::is_packed) return Geometry::component(cells).load(face);
            else {
                const auto value = cells.load(face);
                return Geometry::component(value);
            }
        }
    };
}
#endif
