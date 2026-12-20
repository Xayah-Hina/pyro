#ifndef PYRO_SOLVER_FLUID_PROJECTION_CUH
#define PYRO_SOLVER_FLUID_PROJECTION_CUH
#include "flow_boundary.cuh"
#include "solver/core/block.cuh"
#include "solver/core/memory.cuh"
#include "solver/grid/boundary.cuh"
#include "solver/grid/control_volume.cuh"
#include "solver/grid/field.cuh"
#include "solver/grid/grid.cuh"
#include "solver/grid/types.cuh"
#include "solver/numerics/differential_operators.cuh"
#include "solver/numerics/linear/poisson.cuh"
#include "solver/numerics/linear/system.cuh"
#include "solver/numerics/types.cuh"
#include "types.cuh"
#include <concepts>
#include <cuda/launch>
#include <cuda/stream>
#include <type_traits>

namespace pyro {
    namespace detail {
        template <typename View, typename Domain, VectorLayout layout>
        concept ProjectionView = OnGrid<View, Domain> && (View::FieldType::vector_layout == layout) && (View::FieldType::layout != Storage::Array) && std::same_as<typename View::FieldType::Format, std::conditional_t<View::FieldType::is_packed, FP32x4, FP32>>;

        template <typename View, typename Domain, VectorLayout layout>
        concept ProjectionVelocity = ProjectionView<View, Domain, layout> && WritableField<View>;

        template <typename Op, typename Faces, typename Write, typename Target>
        __global__ void cell_pressure_rhs(Block3D::Config config, Op op, Faces faces, Write rhs, BoundaryValues<float> pressure, Target target) {
            const int3 index = cuda::gpu_thread.index_as<int>(cuda::grid, config);
            if (!Block3D::contains(index, Op::Domain::resolution)) return;
            float value = -DifferentialOperators<2>::divergence(faces, index);
            if constexpr (std::same_as<Target, float>) value += target;
            else if constexpr (!std::is_null_pointer_v<Target>) value += target.load(index);
            value += op.rhs_shift(index, pressure);
            rhs.store(index, value);
        }

        template <typename Op, typename Cells, typename Faces, typename Read, typename Status>
        __global__ void correct_face_velocity(Block3D::Config config, Op op, Cells cells, Faces faces, Read phi, BoundaryValues<float> pressure, Status status) {
            if constexpr (requires { status.failed(); }) {
                if (status.failed()) return;
            } else if constexpr (!std::is_null_pointer_v<Status>) {
                if (*status != SolveStatus::Success) return;
            }

            const int3 index = cuda::gpu_thread.index_as<int>(cuda::grid, config);
            if (!Block3D::contains(index, Op::Domain::resolution)) return;
            constexpr bool collocated = !std::is_null_pointer_v<Cells>;
            const auto correct        = [&]<Axis axis>(auto face) -> float {
                using Geometry  = FieldAxis<typename Read::Lattice, axis>;
                const int i     = Geometry::component(index);
                const float low = op.template face_correction<axis>(phi, index, pressure);
                face.store(index, face.load(index) - low);
                const bool last = i == Geometry::length - 1;
                if (collocated || last) {
                    int3 next                 = index;
                    Geometry::component(next) = i + 1;
                    const float high          = op.template face_correction<axis>(phi, next, pressure);
                    if (last) face.store(next, face.load(next) - high);
                    if constexpr (collocated) return .5f * (low + high);
                }
                return 0.f;
            };

            const float x = correct.template operator()<Axis::X>(faces.x);
            const float y = correct.template operator()<Axis::Y>(faces.y);
            const float z = correct.template operator()<Axis::Z>(faces.z);
            if constexpr (collocated) {
                const auto u = cells.load(index);
                cells.store(index, {u.x - x, u.y - y, u.z - z});
            }
        }

        template <typename Domain>
        struct VertexPressureRhs {
            template <typename Cells, typename Write, typename Target>
            __device__ static void run(int3 p, VertexPoisson<Domain> op, Cells cells, Write rhs, unsigned fixed, BoundaryValues<float> values, Target target) {
                if (op.prescribed(p)) {
                    rhs.store(p, op.boundary_value(p, values));
                    return;
                }
                constexpr auto n   = Domain::resolution;
                constexpr auto inv = Domain::inverse_spacing;
                const float weight = ControlVolume<typename VertexPoisson<Domain>::Vector>::weight(p);
                auto flux          = DifferentialOperators<2>::vertex_flux(cells, p);
                unsigned edges     = op.sides(p);
                while (edges) {
                    const int i = __ffs(edges) - 1;
                    edges &= edges - 1;
                    const auto axis   = Axis(i / 2);
                    auto& normal      = axis == Axis::X ? flux.x : axis == Axis::Y ? flux.y : flux.z;
                    const float value = 2.f * weight * values.at(axis, Side(i % 2));
                    if (fixed & (1u << i)) normal += value;
                    else normal = -value * op.load_scale[i];
                }
                float b = -(flux.x * inv.x + flux.y * inv.y + flux.z * inv.z);
                if constexpr (std::same_as<Target, float>) b += weight * target;
                else if constexpr (!std::is_null_pointer_v<Target>) {
                    static_assert(std::same_as<typename Target::FieldType::Domain, Domain>);
                    if constexpr (Target::Lattice::location == Location::Vertex) b += weight * target.load(p);
                    else {
                        static_assert(Target::Lattice::location == Location::Cell);
                        float sum = 0.f;
#pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            const int3 q{p.x - (k & 1), p.y - ((k >> 1) & 1), p.z - (k >> 2)};
                            if (unsigned(q.x) < n.x && unsigned(q.y) < n.y && unsigned(q.z) < n.z) sum += target.load(q);
                        }
                        b += .125f * sum;
                    }
                }
                rhs.store(p, b + op.rhs_shift(p, values));
            }
        };

        struct CorrectCellVelocity {
            template <typename Cells, typename Read, typename Status>
            __device__ static void run(int3 p, Cells cells, Read phi, Status status) {
                if constexpr (requires { status.failed(); }) {
                    if (status.failed()) return;
                } else if constexpr (!std::is_null_pointer_v<Status>) {
                    if (*status != SolveStatus::Success) return;
                }
                const auto g = DifferentialOperators<2>::template gradient<Location::Cell>(phi, p);
                const auto v = cells.load(p);
                cells.store(p, {v.x - g.x, v.y - g.y, v.z - g.z});
            }
        };
    }

    template <typename Domain, GridArrangement arrangement, typename Coefficient = void>
        requires (arrangement != GridArrangement::CellVertex || std::is_void_v<Coefficient>)
    struct Projection {
        static constexpr bool vertex_pressure = arrangement == GridArrangement::CellVertex;
        static constexpr auto carrier_layout  = vertex_pressure ? VectorLayout::Cell : VectorLayout::MAC;
        using Matrix                          = std::conditional_t<vertex_pressure, VertexPoisson<Domain>, CellPoisson<Domain, Coefficient>>;
        using Potential                       = typename Matrix::Vector;

        const FlowBoundary boundary;
        constexpr explicit Projection(const FlowConditions& conditions)
            : boundary(conditions) {}

        static constexpr BoundaryConditions pressure_conditions(const FlowConditions& conditions) {
            const auto face = [&](Axis axis, Side side) -> FaceCondition {
                const auto rule = conditions.at(axis, side);
                if (rule.kind == FlowCondition::PressureDirichlet) return {Condition::Dirichlet};
                if (rule.kind == FlowCondition::PressureRobin) return {Condition::Robin, rule.a, rule.b};
                return {Condition::Neumann};
            };
            return {face(Axis::X, Side::Low), face(Axis::X, Side::High), face(Axis::Y, Side::Low), face(Axis::Y, Side::High), face(Axis::Z, Side::Low), face(Axis::Z, Side::High)};
        }

        template <detail::ProjectionView<Domain, carrier_layout> Carrier, typename Target>
            requires (std::is_null_pointer_v<Target> || std::same_as<Target, float> || detail::LinearVector<Target, Domain, Location::Cell, false> || (vertex_pressure && detail::LinearVector<Target, Domain, Location::Vertex, false>) )
        void build_rhs(const Matrix& op, Carrier velocity, typename Potential::WriteView rhs, const BoundaryValues<float>& values, cuda::stream_ref stream, Target target) const {
            if constexpr (vertex_pressure) ControlVolume<Potential>::template launch<detail::VertexPressureRhs<Domain>>(stream, op, velocity, rhs, boundary.fixed, pressure_values(values), target);
            else cuda::launch(stream, config, detail::cell_pressure_rhs<Matrix, Carrier, typename Potential::WriteView, Target>, op, velocity, rhs, pressure_values(values), target);
        }

        template <detail::ProjectionVelocity<Domain, carrier_layout> Carrier, typename Cells, typename Status>
        void correct(const Matrix& op, Carrier velocity, Cells cells, typename Potential::ReadView phi, const BoundaryValues<float>& values, cuda::stream_ref stream, Status status) const {
            static_assert(arrangement == GridArrangement::CellFace ? detail::ProjectionVelocity<Cells, Domain, VectorLayout::Cell> : std::is_null_pointer_v<Cells>);
            if constexpr (vertex_pressure) ControlVolume<typename Carrier::Lattice>::template launch<detail::CorrectCellVelocity>(stream, velocity, phi, status);
            else cuda::launch(stream, config, detail::correct_face_velocity<Matrix, Cells, Carrier, typename Potential::ReadView, Status>, op, cells, velocity, phi, pressure_values(values), status);
        }

        template <detail::ProjectionVelocity<Domain, carrier_layout> Carrier, typename Cells, typename Solve, typename Status, typename Target>
        void project(const Matrix& op, Carrier velocity, Cells cells, typename Potential::WriteView rhs, Potential& phi, Solve solve, Status status, const BoundaryValues<float>& values, Target target, cuda::stream_ref stream) const {
            build_rhs(op, velocity, rhs, values, stream, target);
            solve(typename Potential::ReadView{{rhs.memory.data}}, phi);
            correct(op, velocity, cells, phi.read_view(), values, stream, status);
        }

    private:
        static constexpr auto config = Block3D::config(Domain::resolution);

        constexpr BoundaryValues<float> pressure_values(BoundaryValues<float> values) const { return FlowBoundary::clear_faces(values, vertex_pressure ? boundary.walls : boundary.fixed); }
    };
}
#endif
