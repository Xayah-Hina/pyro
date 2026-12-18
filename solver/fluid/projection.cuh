#ifndef PYRO_SOLVER_FLUID_PROJECTION_CUH
#define PYRO_SOLVER_FLUID_PROJECTION_CUH
#include "projection_boundary.cuh"
#include "solver/core/block.cuh"
#include "solver/grid/types.cuh"
#include "solver/numerics/differential_operators.cuh"
#include "solver/numerics/linear/krylov.cuh"
#include "solver/numerics/linear/multigrid.cuh"
#include "solver/numerics/linear/poisson.cuh"
#include "solver/numerics/linear/solve_control.cuh"
#include "solver/numerics/types.cuh"
#include <concepts>
#include <cstddef>
#include <cuda/buffer>
#include <cuda/cmath>
#include <cuda/launch>
#include <cuda/memory_pool>
#include <cuda/std/array>
#include <cuda/stream>
#include <type_traits>

namespace pyro {
    enum struct ProjectionFaces : unsigned char { Reconstruct, Provided };
    enum struct FaceReconstruction { Reconstruct, Increment, Save, Restore };

    template <typename Cells, typename Faces>
    struct FaceHistory {
        Cells base, input;
        Faces base_faces, input_faces;
        float blend;
    };

    namespace detail {
        template <typename View, typename Domain, VectorLayout layout>
        concept ProjectionView = OnGrid<View, Domain> && (View::FieldType::vector_layout == layout) && (View::FieldType::layout != Storage::Array) && std::same_as<typename View::FieldType::Format, std::conditional_t<View::FieldType::is_packed, FP32x4, FP32>>;

        template <typename View, typename Domain, VectorLayout layout>
        concept ProjectionVelocity = ProjectionView<View, Domain, layout> && WritableField<View>;

        template <typename Op, typename Domain>
        concept ProjectionOperator = std::same_as<typename Op::Domain, Domain> && (!Op::has_mass_term);

        template <typename View, typename Domain>
        concept ProjectionTarget = std::is_null_pointer_v<View> || std::same_as<View, float> || PoissonCell<View, Domain, false>;

        template <FaceReconstruction mode, typename Cells, typename Faces, typename History>
        __global__ void reconstruct_faces(Block3D::Config config, Cells cells, Faces faces, unsigned fixed, BoundaryValues<float> values, History history) {
            const int3 index = cuda::gpu_thread.index_as<int>(cuda::grid, config);
            if (!Block3D::contains(index, Cells::FieldType::Domain::resolution)) return;

            const auto write = [&]<Axis axis>(auto face) {
                using Geometry   = FieldAxis<typename Cells::Lattice, axis>;
                const auto store = [&](int3 p) {
                    const auto predict = [&](auto src) { return ProjectionBoundary::predict<axis>(src, p, fixed, values); };
                    float value        = predict(cells);
                    if constexpr (mode != FaceReconstruction::Reconstruct) {
                        const int i = Geometry::component(p);
                        if ((i == 0 || i == Geometry::length) && (fixed & FlowFace::bit(axis, i ? Side::High : Side::Low))) {
                            face.store(p, value);
                            return;
                        }
                        if constexpr (mode == FaceReconstruction::Save) value = face.load(p) - value;
                        if constexpr (mode == FaceReconstruction::Restore) value += face.load(p);
                        if constexpr (mode == FaceReconstruction::Increment) {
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
        __global__ void projection_rhs(Block3D::Config config, Op op, Faces faces, Write rhs, BoundaryValues<float> pressure, Target target) {
            const int3 index = cuda::gpu_thread.index_as<int>(cuda::grid, config);
            if (!Block3D::contains(index, Op::Domain::resolution)) return;
            float value = -DifferentialOperators<2>::divergence(faces, index);
            if constexpr (std::same_as<Target, float>) value += target;
            else if constexpr (!std::is_null_pointer_v<Target>) value += target.load(index);
            value += op.rhs_shift(index, pressure);
            rhs.store(index, value);
        }

        template <typename Op, typename Cells, typename Faces, typename Read, typename Status>
        __global__ void correct_velocity(Block3D::Config config, Op op, Cells cells, Faces faces, Read phi, BoundaryValues<float> pressure, Status status) {
            if constexpr (requires { status.failed(); }) {
                if (status.failed()) return;
            } else if constexpr (!std::is_null_pointer_v<Status>) {
                if (solve_failed(*status)) return;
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
    }

    template <LinearMethod method, typename Solver, typename System, typename Budget, MultigridProjection... mode>
    struct KrylovIteration {
        static constexpr auto algorithm = method;
        static constexpr bool fixed     = std::same_as<Budget, FixedBudget>;
        using Problem                   = System;
        using Report                    = typename Solver::Report;
        using Work                      = typename Solver::template WorkspaceFor<method, System>;

        System system;
        Budget budget;
        std::conditional_t<method == LinearMethod::CachedDiagonalPCG, typename Solver::Vector::ReadView, std::nullptr_t> inverse{};

        const auto& matrix() const {
            if constexpr (method == LinearMethod::MGPCG) return system.op;
            else return system;
        }

        template <InitialGuess guess, typename Rhs, typename Field, typename Output>
        auto solve(Rhs rhs, Field& phi, Work work, Output output, cuda::stream_ref stream) const {
            if constexpr (fixed) {
                Solver::template solve_fixed<method, guess, mode...>(system, rhs, phi, work, budget, output, stream, inverse);
                return output;
            } else if constexpr (std::is_null_pointer_v<Output>) return Solver::template solve_until<method, guess, mode...>(system, rhs, phi, work, budget, stream, inverse);
            else {
                Solver::template solve_until<method, guess, mode...>(system, rhs, phi, work, budget, *output, stream, inverse);
                return *output;
            }
        }
    };

    template <typename MG, typename Budget>
    struct MultigridIteration {
        static constexpr auto algorithm = LinearMethod::Multigrid;
        static constexpr bool fixed     = std::same_as<Budget, FixedBudget>;
        using Problem                   = MG;
        using Report                    = typename MG::Report;
        using Work                      = typename MG::Workspace;

        MG system;
        Budget budget;

        const auto& matrix() const { return system.op; }

        template <InitialGuess guess, typename Rhs, typename Field, typename Output>
        auto solve(Rhs rhs, Field& phi, Work work, Output output, cuda::stream_ref stream) const {
            if constexpr (fixed) {
                system.template solve_fixed<guess>(rhs, phi, work, budget, output, stream);
                return output;
            } else if constexpr (std::is_null_pointer_v<Output>) return system.template solve_until<guess>(rhs, phi, work, budget, stream);
            else {
                system.template solve_until<guess>(rhs, phi, work, budget, *output, stream);
                return *output;
            }
        }
    };

    template <typename Domain>
    struct Projection {
        using Potential = Field<Domain, FP32, Location::Cell, Storage::Linear, NoGhost>;

        template <typename SolverWorkspace>
        struct Workspace {
            static constexpr std::size_t alignment     = SolverWorkspace::alignment;
            static constexpr std::size_t solver_offset = cuda::round_up(Potential::Memory::byte_count, alignment);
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

        template <FaceReconstruction mode, detail::ProjectionView<Domain, VectorLayout::Cell> Cells, detail::ProjectionVelocity<Domain, VectorLayout::MAC> Faces, typename History>
        void reconstruct_faces(Cells cells, Faces faces, const BoundaryValues<float>& values, cuda::stream_ref stream, History history) const {
            cuda::launch(stream, config, detail::reconstruct_faces<mode, Cells, Faces, History>, cells, faces, boundary.fixed, boundary.velocity_values(values), history);
        }

        template <detail::ProjectionOperator<Domain> Op, detail::ProjectionView<Domain, VectorLayout::MAC> Faces, detail::PoissonCell<Domain, true> Write, detail::ProjectionTarget<Domain> Target>
        void build_rhs(const Op& op, Faces faces, Write rhs, const BoundaryValues<float>& values, cuda::stream_ref stream, Target target) const {
            cuda::launch(stream, config, detail::projection_rhs<Op, Faces, Write, Target>, op, faces, rhs, boundary.pressure_values(values), target);
        }

        template <detail::ProjectionOperator<Domain> Op, detail::ProjectionVelocity<Domain, VectorLayout::MAC> Faces, detail::PoissonCell<Domain, false> Read, typename Status>
        void correct_faces(const Op& op, Faces faces, Read phi, const BoundaryValues<float>& values, cuda::stream_ref stream, Status status) const {
            cuda::launch(stream, config, detail::correct_velocity<Op, std::nullptr_t, Faces, Read, Status>, op, nullptr, faces, phi, boundary.pressure_values(values), status);
        }

        template <detail::ProjectionOperator<Domain> Op, detail::ProjectionVelocity<Domain, VectorLayout::Cell> Cells, detail::ProjectionVelocity<Domain, VectorLayout::MAC> Faces, detail::PoissonCell<Domain, false> Read, typename Status>
        void correct_cells(const Op& op, Cells cells, Faces faces, Read phi, const BoundaryValues<float>& values, cuda::stream_ref stream, Status status) const {
            cuda::launch(stream, config, detail::correct_velocity<Op, Cells, Faces, Read, Status>, op, cells, faces, phi, boundary.pressure_values(values), status);
        }

        template <InitialGuess guess, ProjectionFaces input_faces, typename Cells, detail::ProjectionVelocity<Domain, VectorLayout::MAC> Faces, typename Rhs, typename Field, typename Iteration, typename Output, detail::ProjectionTarget<Domain> Target>
        auto project(Cells cells, Faces faces, Rhs& rhs, Field& phi, const Iteration& solver, typename Iteration::Work work, Output output, const BoundaryValues<float>& values, Target target, cuda::stream_ref stream) const {
            if constexpr (input_faces == ProjectionFaces::Provided) boundary.prepare_faces(faces, values, stream);
            else reconstruct_faces<FaceReconstruction::Reconstruct>(cells, faces, values, stream, nullptr);
            const auto status = [&] {
                if constexpr (Iteration::fixed) return &output->status;
                else return nullptr;
            }();
            return project_prepared(cells, faces, rhs.write_view(), phi, solver, work, output, values, target, stream, guess, status);
        }

        template <typename Cells, detail::ProjectionVelocity<Domain, VectorLayout::MAC> Faces, detail::PoissonCell<Domain, true> Write, typename Field, typename Iteration, typename Output, detail::ProjectionTarget<Domain> Target, typename Status>
        auto project_prepared(Cells cells, Faces faces, Write destination, Field& phi, const Iteration& solver, typename Iteration::Work work, Output output, const BoundaryValues<float>& values, Target target, cuda::stream_ref stream, InitialGuess guess, Status status) const {
            const auto& op = solver.matrix();
            build_rhs(op, faces, destination, values, stream, target);
            const typename Write::FieldType::ReadView rhs{{destination.memory.data}};
            const auto report = guess == InitialGuess::Zero ? solver.template solve<InitialGuess::Zero>(rhs, phi, work, output, stream) : solver.template solve<InitialGuess::Existing>(rhs, phi, work, output, stream);
            if constexpr (!Iteration::fixed)
                if (solve_failed(report.status)) return report;
            if constexpr (std::is_null_pointer_v<Cells>) correct_faces(op, faces, phi.read_view(), values, stream, status);
            else correct_cells(op, cells, faces, phi.read_view(), values, stream, status);
            return report;
        }

    private:
        static constexpr auto config = Block3D::config(Domain::resolution);
    };
}
#endif
