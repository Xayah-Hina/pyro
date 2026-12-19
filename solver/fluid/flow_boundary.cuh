#ifndef PYRO_SOLVER_FLUID_FLOW_BOUNDARY_CUH
#define PYRO_SOLVER_FLUID_FLOW_BOUNDARY_CUH
#include "solver/grid/boundary.cuh"
#include "solver/grid/types.cuh"
#include "types.cuh"
#include <cuda/launch>
#include <cuda/stream>

namespace pyro {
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

    namespace detail {
        template <Axis axis, typename Face>
        __global__ void constrain_normal_faces(Face face, unsigned fixed, float low, float high) {
            constexpr auto n     = Face::Lattice::Domain::resolution;
            constexpr int width  = axis == Axis::X ? n.y : n.x;
            constexpr int height = axis == Axis::Z ? n.y : n.z;
            const int i          = cuda::gpu_thread.index_as<int>(cuda::grid).x;
            if (i >= width * height) return;
            const int a = i % width;
            const int b = i / width;
            int3 index  = axis == Axis::X ? int3{0, a, b} : axis == Axis::Y ? int3{a, 0, b} : int3{a, b, 0};
            if (fixed & 1u) face.store(index, -low);
            if (fixed & 2u) {
                FieldAxis<typename Face::Lattice, axis>::component(index) = FieldAxis<typename Face::Lattice, axis>::length;
                face.store(index, high);
            }
        }
    }

    struct FlowBoundary {
        unsigned fixed{}, walls{};

        constexpr explicit FlowBoundary(const FlowConditions& conditions) {
            for (auto axis : {Axis::X, Axis::Y, Axis::Z})
                for (auto side : {Side::Low, Side::High}) {
                    const auto& face = conditions.at(axis, side);
                    if (face.is_wall()) walls |= FlowFace::bit(axis, side);
                    if (face.fixes_normal_velocity()) fixed |= FlowFace::bit(axis, side);
                }
        }

        static constexpr BoundaryValues<float> clear_faces(BoundaryValues<float> values, unsigned mask) {
            if (mask & 1u) values.x_low = 0.f;
            if (mask & 2u) values.x_high = 0.f;
            if (mask & 4u) values.y_low = 0.f;
            if (mask & 8u) values.y_high = 0.f;
            if (mask & 16u) values.z_low = 0.f;
            if (mask & 32u) values.z_high = 0.f;
            return values;
        }

        static constexpr BoundaryConditions pressure_conditions(const FlowConditions& conditions) {
            const auto face = [&](Axis axis, Side side) -> FaceCondition {
                const auto rule = conditions.at(axis, side);
                if (rule.kind == FlowCondition::PressureDirichlet) return {Condition::Dirichlet};
                if (rule.kind == FlowCondition::PressureRobin) return {Condition::Robin, rule.a, rule.b};
                return {Condition::Neumann};
            };
            return {face(Axis::X, Side::Low), face(Axis::X, Side::High), face(Axis::Y, Side::Low), face(Axis::Y, Side::High), face(Axis::Z, Side::Low), face(Axis::Z, Side::High)};
        }

        constexpr BoundaryValues<float> pressure_values(BoundaryValues<float> values) const { return clear_faces(values, fixed); }
        constexpr BoundaryValues<float> velocity_values(BoundaryValues<float> values) const { return clear_faces(values, walls | ~fixed); }

        template <typename Faces>
            requires (Faces::FieldType::vector_layout == VectorLayout::MAC)
        void prepare_faces(Faces faces, const BoundaryValues<float>& values, cuda::stream_ref stream) const {
            const auto normal  = velocity_values(values);
            const auto prepare = [&]<Axis axis>(auto face) {
                const unsigned fixed = (this->fixed >> (2 * static_cast<int>(axis))) & 3u;
                if (!fixed) return;
                constexpr int count = Faces::FieldType::Domain::template index_box<Location::Cell>().size() / FieldAxis<typename decltype(face)::Lattice, axis>::length;
                cuda::launch(stream, cuda::distribute<256>(count), detail::constrain_normal_faces<axis, decltype(face)>, face, fixed, normal.at(axis, Side::Low), normal.at(axis, Side::High));
            };
            prepare.template operator()<Axis::X>(faces.x);
            prepare.template operator()<Axis::Y>(faces.y);
            prepare.template operator()<Axis::Z>(faces.z);
        }
    };
}
#endif
