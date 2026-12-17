#ifndef PYRO_SOLVER_FLUID_PROJECTION_CUH
#define PYRO_SOLVER_FLUID_PROJECTION_CUH
#include "projection_boundary.cuh"
#include "solver/core/block.cuh"
#include "solver/numerics/differential_operators.cuh"
#include "solver/numerics/linear/krylov.cuh"
#include "solver/numerics/linear/multigrid.cuh"
#include "solver/numerics/linear/poisson.cuh"
#include "solver/numerics/linear/solve_control.cuh"
#include "solver/numerics/types.cuh"
#include <concepts>
#include <cstddef>
#include <cuda/buffer>
#include <cuda/memory_pool>
#include <cuda/std/array>
#include <cuda/stream>
#include <type_traits>

namespace pyro {
    namespace detail {
        template <typename View, typename Domain, VectorLayout layout>
        concept ProjectionView = OnGrid<View, Domain> && (View::FieldType::vector_layout == layout) && (View::FieldType::layout != Storage::Array) && std::same_as<typename View::FieldType::Format, std::conditional_t<View::FieldType::is_packed, FP32x4, FP32>>;

        template <typename View, typename Domain, VectorLayout layout>
        concept ProjectionVelocity = ProjectionView<View, Domain, layout> && WritableField<View>;

        template <typename Op, typename Domain>
        concept ProjectionOperator = std::same_as<typename Op::Domain, Domain> && (!Op::has_mass_term);

        template <typename View, typename Domain>
        concept ProjectionTarget = std::is_null_pointer_v<View> || PoissonCell<View, Domain, false>;

        template <typename Cells, typename Faces>
        struct FaceHistory {
            Cells base, input;
            Faces base_faces, input_faces;
            float blend;
        };

        enum struct Defect { Reconstruct, Increment, Save, Restore };

        template <Defect mode, typename Cells, typename Faces, typename History>
        __global__ void reconstruct_faces(Cells cells, Faces faces, unsigned fixed, BoundaryValues<float> values, History history) {
            const int3 index = Block3D<32, 4, 2>::index();
            if (!Block3D<32, 4, 2>::contains(index, Cells::FieldType::Domain::resolution)) return;

            const auto write = [&]<Axis axis>(auto face) {
                using Geometry   = FieldAxis<typename Cells::Lattice, axis>;
                const auto store = [&](int3 p) {
                    const auto predict = [&](auto src) { return ProjectionBoundary::predict<axis>(src, p, fixed, values); };
                    float value        = predict(cells);
                    if constexpr (mode != Defect::Reconstruct) {
                        const int i = Geometry::component(p);
                        if ((i == 0 || i == Geometry::length) && (fixed & FlowFace::bit(axis, i ? Side::High : Side::Low))) {
                            face.store(p, value);
                            return;
                        }
                        if constexpr (mode == Defect::Save) value = face.load(p) - value;
                        if constexpr (mode == Defect::Restore) value += face.load(p);
                        if constexpr (mode == Defect::Increment) {
                            const float a = Geometry::component(history.base_faces).load(p) - predict(history.base);
                            if (history.blend == 0.f) value += a;
                            else {
                                const float b = Geometry::component(history.input_faces).load(p) - predict(history.input);
                                value += fmaf(history.blend, b - a, a);
                            }
                        }
                    }
                    face.store(p, value);
                };

                store(index);
                if (Geometry::component(index) == Geometry::length - 1) {
                    int3 end = index;
                    ++Geometry::component(end);
                    store(end);
                }
            };

            write.template operator()<Axis::X>(faces.x);
            write.template operator()<Axis::Y>(faces.y);
            write.template operator()<Axis::Z>(faces.z);
        }

        template <typename Op, typename Faces, typename Write, typename Target>
        __global__ void projection_rhs(Op op, Faces faces, Write rhs, BoundaryValues<float> pressure, Target target) {
            const int3 index = Block3D<32, 4, 2>::index();
            if (!Block3D<32, 4, 2>::contains(index, Op::Domain::resolution)) return;
            float value = -DifferentialOperators<2>::divergence(faces, index);
            if constexpr (!std::is_null_pointer_v<Target>) value += target.load(index);
            value += op.rhs_shift(index, pressure);
            rhs.store(index, value);
        }

        template <typename Op, typename Cells, typename Faces, typename Read, typename Status>
        __global__ void correct_velocity(Op op, Cells cells, Faces faces, Read phi, BoundaryValues<float> pressure, Status status) {
            if constexpr (requires { status.failed(); }) {
                if (status.failed()) return;
            } else if constexpr (!std::is_null_pointer_v<Status>) {
                if (solve_failed(*status)) return;
            }

            const int3 index = Block3D<32, 4, 2>::index();
            if (!Block3D<32, 4, 2>::contains(index, Op::Domain::resolution)) return;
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
    }

    template <typename Op, typename Launch>
    struct PressureSolve {
        const Op op;
        cuda::stream_ref stream;
        Launch launch;

        template <typename Rhs, typename FieldType, typename Correct>
        auto execute(Rhs rhs, FieldType& phi, const Correct& correct) const {
            const auto result = launch(op, rhs, phi, stream);
            if constexpr (std::is_pointer_v<decltype(result)>) correct(&result->status);
            else if (!solve_failed(result.status)) correct(nullptr);
            return result;
        }
    };

    template <typename Domain>
    struct Projection {
        using Potential = Field<Domain, FP32, Location::Cell, Storage::Linear, NoGhost>;

        template <typename SolverWorkspace>
        struct Workspace {
            static constexpr std::size_t alignment     = SolverWorkspace::alignment;
            static constexpr std::size_t solver_offset = (Potential::Memory::byte_count + alignment - 1) / alignment * alignment;
            static constexpr std::size_t byte_count    = solver_offset + SolverWorkspace::byte_count;

            typename Potential::WriteView rhs;
            SolverWorkspace solver;

            explicit Workspace(std::byte* storage)
                : rhs{{reinterpret_cast<float*>(storage)}},
                  solver(storage + solver_offset) {}
        };

        const ProjectionBoundary boundary;

        constexpr explicit Projection(const FlowConditions& conditions)
            : boundary(conditions) {}

        template <LinearMethod method, InitialGuess guess, typename Solver, MultigridProjection... projection, typename System, typename Budget, typename Output, typename Inverse>
            requires std::same_as<typename System::Domain, Domain> && (std::same_as<Output, typename Solver::Report*> || (!std::same_as<Budget, FixedBudget> && std::is_null_pointer_v<Output>) ) && (method == LinearMethod::CachedDiagonalPCG ? detail::PoissonCell<Inverse, Domain, false> : std::is_null_pointer_v<Inverse>)
        static auto bind_krylov(const System& system, typename Solver::template WorkspaceFor<method, System> work, Budget budget, cuda::stream_ref stream, Output output, Inverse inverse) {
            const auto& op = [&]() -> const auto& {
                if constexpr (method == LinearMethod::MGPCG) return system.op;
                else return system;
            }();
            return PressureSolve{op, stream, [=, &system](const auto& matrix, auto rhs, auto& phi, cuda::stream_ref queue) {
                                     const auto& problem = [&]() -> const auto& {
                                         if constexpr (method == LinearMethod::MGPCG) return system;
                                         else return matrix;
                                     }();
                                     if constexpr (std::same_as<Budget, FixedBudget>) {
                                         Solver::template solve_fixed<method, guess, projection...>(problem, rhs, phi, work, budget, output, queue, inverse);
                                         return output;
                                     } else if constexpr (std::is_pointer_v<Output>) {
                                         Solver::template solve_until<method, guess, projection...>(problem, rhs, phi, work, budget, *output, queue, inverse);
                                         return *output;
                                     } else return Solver::template solve_until<method, guess, projection...>(problem, rhs, phi, work, budget, queue, inverse);
                                 }};
        }

        template <InitialGuess guess, typename MG, typename Budget, typename Output>
            requires std::same_as<typename MG::Domain, Domain> && ((std::same_as<Budget, FixedBudget> && std::same_as<Output, typename MG::Report*>) || (!std::same_as<Budget, FixedBudget> && (std::is_null_pointer_v<Output> || std::same_as<Output, typename MG::Report*>) ))
        static auto bind_multigrid(const MG& mg, typename MG::Workspace work, Budget budget, cuda::stream_ref stream, Output output) {
            return PressureSolve{mg.op, stream, [=, &mg](const auto&, auto rhs, auto& phi, cuda::stream_ref queue) {
                                     if constexpr (std::same_as<Budget, FixedBudget>) {
                                         mg.template solve_fixed<guess>(rhs, phi, work, budget, output, queue);
                                         return output;
                                     } else if constexpr (std::is_pointer_v<Output>) {
                                         mg.template solve_until<guess>(rhs, phi, work, budget, *output, queue);
                                         return *output;
                                     } else return mg.template solve_until<guess>(rhs, phi, work, budget, queue);
                                 }};
        }

        template <detail::Defect mode, detail::ProjectionView<Domain, VectorLayout::Cell> Cells, detail::ProjectionVelocity<Domain, VectorLayout::MAC> Faces, typename History>
        void reconstruct_faces(Cells cells, Faces faces, const BoundaryValues<float>& values, cuda::stream_ref stream, History history) const {
            detail::reconstruct_faces<mode><<<blocks, threads, 0, stream.get()>>>(cells, faces, boundary.fixed, boundary.velocity_values(values), history);
        }

        template <detail::ProjectionOperator<Domain> Op, detail::ProjectionView<Domain, VectorLayout::MAC> Faces, detail::PoissonCell<Domain, true> Write, detail::ProjectionTarget<Domain> Target>
        void build_rhs(const Op& op, Faces faces, Write rhs, const BoundaryValues<float>& values, cuda::stream_ref stream, Target target) const {
            detail::projection_rhs<<<blocks, threads, 0, stream.get()>>>(op, faces, rhs, boundary.pressure_values(values), target);
        }

        template <detail::ProjectionOperator<Domain> Op, detail::ProjectionVelocity<Domain, VectorLayout::MAC> Faces, detail::PoissonCell<Domain, false> Read, typename Status>
        void correct_faces(const Op& op, Faces faces, Read phi, const BoundaryValues<float>& values, cuda::stream_ref stream, Status status) const {
            detail::correct_velocity<<<blocks, threads, 0, stream.get()>>>(op, nullptr, faces, phi, boundary.pressure_values(values), status);
        }

        template <detail::ProjectionOperator<Domain> Op, detail::ProjectionVelocity<Domain, VectorLayout::Cell> Cells, detail::ProjectionVelocity<Domain, VectorLayout::MAC> Faces, detail::PoissonCell<Domain, false> Read, typename Status>
        void correct_cells(const Op& op, Cells cells, Faces faces, Read phi, const BoundaryValues<float>& values, cuda::stream_ref stream, Status status) const {
            detail::correct_velocity<<<blocks, threads, 0, stream.get()>>>(op, cells, faces, phi, boundary.pressure_values(values), status);
        }

        template <detail::ProjectionVelocity<Domain, VectorLayout::MAC> Faces, typename Rhs, typename Potential, detail::ProjectionOperator<Domain> Op, typename Launch, detail::ProjectionTarget<Domain> Target>
        auto project_faces(Faces faces, Rhs& rhs, Potential& phi, const PressureSolve<Op, Launch>& solver, const BoundaryValues<float>& values, Target target) const {
            boundary.prepare_faces(faces, values, solver.stream);
            build_rhs(solver.op, faces, rhs.write_view(), values, solver.stream, target);
            return solver.execute(rhs.read_view(), phi, [&](auto status) { correct_faces(solver.op, faces, phi.read_view(), values, solver.stream, status); });
        }

        template <FacePrediction prediction, detail::ProjectionVelocity<Domain, VectorLayout::Cell> Cells, detail::ProjectionVelocity<Domain, VectorLayout::MAC> Faces, typename Rhs, typename Potential, detail::ProjectionOperator<Domain> Op, typename Launch, detail::ProjectionTarget<Domain> Target>
        auto project_cells(Cells cells, Faces faces, Rhs& rhs, Potential& phi, const PressureSolve<Op, Launch>& solver, const BoundaryValues<float>& values, Target target) const {
            if constexpr (prediction == FacePrediction::Provided) boundary.prepare_faces(faces, values, solver.stream);
            else reconstruct_faces<detail::Defect::Reconstruct>(cells, faces, values, solver.stream, nullptr);
            build_rhs(solver.op, faces, rhs.write_view(), values, solver.stream, target);
            return solver.execute(rhs.read_view(), phi, [&](auto status) { correct_cells(solver.op, cells, faces, phi.read_view(), values, solver.stream, status); });
        }

    private:
        static constexpr auto threads = Block3D<32, 4, 2>::threads;
        static constexpr auto blocks  = Block3D<32, 4, 2>::blocks(Domain::resolution);
    };
}
#endif
