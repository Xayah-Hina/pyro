#ifndef PYRO_FLUID_PROJECTION_CUH
#define PYRO_FLUID_PROJECTION_CUH
#include "projection_boundary.cuh"
#include "../numerics/krylov.cuh"
#include "../numerics/multigrid.cuh"
#include "../numerics/periodic_poisson.cuh"

namespace pyro {
    namespace detail {
        template <typename Lattice, typename Format>
        concept ProjectionStorage = std::same_as<typename Lattice::Format, Format> && (Lattice::layout != Storage::Array);

        template <typename View, typename Domain, PeriodicAxes axes, VectorLayout layout>
        concept ProjectionView = std::same_as<Domain, typename View::FieldType::Domain>
                              && (View::FieldType::periodic == axes) && (View::FieldType::vector_layout == layout)
                              && (ProjectionStorage<typename View::FieldType::X, FP32> || ProjectionStorage<typename View::FieldType::Packed, FP32x4>);

        template <typename View, typename Domain, PeriodicAxes axes, VectorLayout layout>
        concept ProjectionVelocity = ProjectionView<View, Domain, axes, layout> && std::same_as<View, typename View::FieldType::WriteView>;

        template <typename Op, typename Domain, PeriodicAxes axes>
        concept ProjectionOperator = std::same_as<typename Op::Domain, Domain> && (Op::periodic == axes)
                                  && (Op::stencil == PoissonStencil::Second || (axes == PeriodicAxes::XYZ && Op::stencil == PoissonStencil::DivGrad4));

        template <typename View, typename Domain, PeriodicAxes axes>
        concept ProjectionTarget = std::is_null_pointer_v<View> || PoissonCell<View, Domain, axes>;

        template <int order, PeriodicAxes axes>
        concept ProjectionTransfer = order == 2 || (order == 4 && axes == PeriodicAxes::XYZ);

        inline constexpr dim3 projection_threads{32, 4, 2};

        template <typename Domain>
        __device__ bool projection_index(int3& index) {
            constexpr auto n = Domain::resolution;
            constexpr auto block = projection_threads;
            index.x = blockIdx.x * block.x + threadIdx.x;
            index.y = blockIdx.y * block.y + threadIdx.y;
            index.z = blockIdx.z * block.z + threadIdx.z;
            if constexpr (n.x % block.x != 0) if (index.x >= n.x) return false;
            if constexpr (n.y % block.y != 0) if (index.y >= n.y) return false;
            if constexpr (n.z % block.z != 0) if (index.z >= n.z) return false;
            return true;
        }

        template <Axis axis, typename Face>
        __global__ void constrain_normal_faces(Face face, unsigned fixed, float low, float high) {
            constexpr auto n = Face::Lattice::Domain::resolution;
            constexpr int width = axis == Axis::X ? n.y : n.x;
            constexpr int height = axis == Axis::Z ? n.y : n.z;
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= width * height) return;
            const int a = i % width;
            const int b = i / width;
            int3 index = axis == Axis::X ? int3{0, a, b} : axis == Axis::Y ? int3{a, 0, b} : int3{a, b, 0};
            if (fixed & 1u) face.store(index, -low);
            if (fixed & 2u) {
                using Geometry = FieldAxis<typename Face::Lattice, axis>;
                Geometry::component(index) = Geometry::length;
                face.store(index, high);
            }
        }

        template <int order, typename Cells, typename Faces>
        __global__ void reconstruct_faces(Cells cells, Faces faces, unsigned fixed, BoundaryValues<float> values) {
            int3 index;
            if (!projection_index<typename Cells::FieldType::Domain>(index)) return;
            using BoundaryType = ProjectionBoundary<Cells::FieldType::periodic>;
            const auto write = [&]<Axis axis>(auto face) {
                using Geometry = FieldAxis<typename Cells::Lattice, axis>;
                face.store(index, BoundaryType::template predict<axis, order>(cells, index, fixed, values));
                if constexpr (!Geometry::periodic) {
                    if (Geometry::component(index) == Geometry::length - 1) {
                        int3 end = index;
                        ++Geometry::component(end);
                        face.store(end, BoundaryType::template predict<axis, order>(cells, end, fixed, values));
                    }
                }
            };
            write.template operator()<Axis::X>(faces.x);
            write.template operator()<Axis::Y>(faces.y);
            write.template operator()<Axis::Z>(faces.z);
        }

        template <typename Op, typename Faces, typename Write, typename Target>
        __global__ void projection_rhs(Op op, Faces faces, Write rhs, BoundaryValues<float> pressure, Target target) {
            int3 index;
            if (!projection_index<typename Op::Domain>(index)) return;
            const cuda::std::array<Boundary<float>, 3> periodic{};
            const cuda::std::array<BoundaryValues<float>, 3> zero{};
            float value = -Operators<Op::accuracy>::divergence(faces, index, periodic, zero);
            if constexpr (!std::is_null_pointer_v<Target>) value += target.load(index);
            if constexpr (Op::periodic != PeriodicAxes::XYZ) value += op.rhs_shift(index, pressure);
            rhs.store(index, value);
        }

        template <int order, typename Op, typename Cells, typename Faces, typename Read, typename Status>
        __global__ void correct_velocity(Op op, Cells cells, Faces faces, Read phi, BoundaryValues<float> pressure, Status status) {
            if constexpr (requires { status.failed(); }) {
                if (status.failed()) return;
            } else if constexpr (!std::is_null_pointer_v<Status>) {
                if (*status == SolveStatus::Breakdown || *status == SolveStatus::IncompatibleRhs) return;
            }
            int3 index;
            if (!projection_index<typename Op::Domain>(index)) return;
            using Lattice = typename Read::Lattice;
            constexpr bool collocated = !std::is_null_pointer_v<Cells>;
            constexpr bool cache_pressure = collocated && Op::periodic == PeriodicAxes::XYZ;
            int base{};
            float center{};
            if constexpr (cache_pressure) {
                base = phi.offset(index);
                center = phi.memory.load(base);
            }
            const auto correct = [&]<Axis axis>(auto face) -> float {
                using Geometry = FieldAxis<Lattice, axis>;
                const int i = Geometry::component(index);
                if constexpr (cache_pressure) {
                    using Scheme = Difference<Op::accuracy>;
                    using Interpolate = Transfer<order>;
                    constexpr int radius = Scheme::radius + Interpolate::radius - 1;
                    constexpr auto site = decltype(face)::Lattice::location;
                    constexpr int stride = axis == Axis::X ? 1 : axis == Axis::Y ? Lattice::Memory::stride_y : Lattice::Memory::stride_z;
                    float samples[2 * radius + 1];
                    samples[radius] = center;
                    #pragma unroll
                    for (int d = 1; d <= radius; ++d) {
                        const int lo = i < d ? Geometry::wrap(i - d) - i : -d;
                        const int hi = i + d >= Geometry::length ? Geometry::wrap(i + d) - i : d;
                        samples[radius - d] = phi.memory.load(base + lo * stride);
                        samples[radius + d] = phi.memory.load(base + hi * stride);
                    }
                    const auto delta = [&](int offset) {
                        int3 p = index;
                        if constexpr (!Op::constant_coefficient) Geometry::component(p) = Geometry::wrap(i + offset);
                        return op.template face_correction<axis>(p, [&](int d) { return samples[radius + offset + d]; });
                    };
                    const float low = delta(0);
                    face.store(index, face.load(index) - low);
                    return Interpolate::template stencil<site, Location::Cell>({}, [&](int3 shift) {
                        const int offset = Geometry::component(shift);
                        return offset == 0 ? low : delta(offset);
                    });
                } else {
                    const float low = op.template face_correction<axis>(phi, index, pressure);
                    face.store(index, face.load(index) - low);
                    if constexpr (collocated || !Geometry::periodic) {
                        const bool last = i == Geometry::length - 1;
                        if (collocated || last) {
                            int3 next = index;
                            Geometry::component(next) = Geometry::periodic && last ? 0 : i + 1;
                            const float high = op.template face_correction<axis>(phi, next, pressure);
                            if constexpr (!Geometry::periodic) if (last) face.store(next, face.load(next) - high);
                            if constexpr (collocated) return .5f * (low + high);
                        }
                    }
                    return 0.f;
                }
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
            if constexpr (std::is_null_pointer_v<decltype(result)>) correct(nullptr);
            else if constexpr (std::is_pointer_v<decltype(result)>) correct(&result->status);
            else if (result.status != SolveStatus::Breakdown && result.status != SolveStatus::IncompatibleRhs) correct(nullptr);
            return result;
        }
    };

    template <typename GridType, PeriodicAxes axes>
    struct Projection {
        using Domain = GridType;
        const ProjectionBoundary<axes> boundary;

        constexpr explicit Projection(const FlowConditions& conditions = {}) : boundary(conditions) {}

        template <detail::ProjectionOperator<Domain, axes> Op>
            requires (axes == PeriodicAxes::XYZ && Op::constant_coefficient)
        static auto bind_fft(Op op, PeriodicPoisson<Domain>& poisson) {
            return PressureSolve{op, poisson.fft.stream, [&poisson](const Op& matrix, auto rhs, auto& phi, cuda::stream_ref) {
                poisson.template solve<Op::stencil>(rhs, phi.write_view(), static_cast<float>(matrix.beta));
                return nullptr;
            }};
        }

        template <KrylovMethod method, InitialGuess guess, typename Solver = Krylov<Domain, axes>, MultigridProjection projection = MultigridProjection::Fused,
                  typename System, typename Budget, typename Output = std::nullptr_t, typename Inverse = std::nullptr_t>
            requires std::same_as<typename System::Domain, Domain> && (System::periodic == axes)
                  && (std::same_as<Output, typename Solver::Report*> || (!std::same_as<Budget, FixedBudget> && std::is_null_pointer_v<Output>))
                  && (method == KrylovMethod::CachedDiagonalPCG ? detail::PoissonCell<Inverse, Domain, axes> : std::is_null_pointer_v<Inverse>)
        static auto bind_krylov(const System& system, typename Solver::template Work<method, System> work, Budget budget, cuda::stream_ref stream,
                                Output output = nullptr, Inverse inverse = nullptr) {
            const auto& op = [&]() -> const auto& {
                if constexpr (method == KrylovMethod::MGPCG) return system.op;
                else return system;
            }();
            return PressureSolve{op, stream, [=, &system](const auto& matrix, auto rhs, auto& phi, cuda::stream_ref queue) {
                const auto& problem = [&]() -> const auto& {
                    if constexpr (method == KrylovMethod::MGPCG) return system;
                    else return matrix;
                }();
                if constexpr (std::same_as<Budget, FixedBudget>) {
                    Solver::template solve_fixed<method, guess, projection>(problem, rhs, phi, work, budget, output, queue, inverse);
                    return output;
                } else if constexpr (std::is_pointer_v<Output>) {
                    Solver::template solve_until<method, guess, projection>(problem, rhs, phi, work, budget, *output, queue, inverse);
                    return *output;
                } else return Solver::template solve_until<method, guess, projection>(problem, rhs, phi, work, budget, queue, inverse);
            }};
        }

        template <InitialGuess guess, typename MG, typename Budget, typename Output = std::nullptr_t>
            requires std::same_as<typename MG::Domain, Domain> && (MG::periodic == axes)
                  && ((std::same_as<Budget, typename MG::FixedBudget> && std::same_as<Output, typename MG::Report*>)
                   || (std::same_as<Budget, typename MG::Tolerance> && (std::is_null_pointer_v<Output> || std::same_as<Output, typename MG::Report*>)))
        static auto bind_multigrid(const MG& mg, typename MG::Workspace work, Budget budget, cuda::stream_ref stream, Output output = nullptr) {
            return PressureSolve{mg.op, stream, [=, &mg](const auto&, auto rhs, auto& phi, cuda::stream_ref queue) {
                if constexpr (std::same_as<Budget, typename MG::FixedBudget>) {
                    mg.template solve_fixed<guess>(rhs, phi, work, budget, output, queue);
                    return output;
                } else if constexpr (std::is_pointer_v<Output>) {
                    mg.template solve_until<guess>(rhs, phi, work, budget, *output, queue);
                    return *output;
                } else return mg.template solve_until<guess>(rhs, phi, work, budget, queue);
            }};
        }

        template <detail::ProjectionVelocity<Domain, axes, VectorLayout::MAC> Faces>
        void prepare_faces(Faces faces, const BoundaryValues<float>& values, cuda::stream_ref stream) const {
            if constexpr (axes != PeriodicAxes::XYZ) {
                const auto normal = boundary.velocity_values(values);
                const auto prepare = [&]<Axis axis>(auto face) {
                    using Geometry = FieldAxis<typename decltype(face)::Lattice, axis>;
                    if constexpr (!Geometry::periodic) {
                        const unsigned fixed = (boundary.fixed >> (2 * static_cast<int>(axis))) & 3u;
                        if (!fixed) return;
                        constexpr int count = Domain::template index_box<Location::Cell>().size() / Geometry::length;
                        detail::constrain_normal_faces<axis><<<(count + 255) / 256, 256, 0, stream.get()>>>(
                            face, fixed, normal.at(axis, Side::Low), normal.at(axis, Side::High));
                    }
                };
                prepare.template operator()<Axis::X>(faces.x);
                prepare.template operator()<Axis::Y>(faces.y);
                prepare.template operator()<Axis::Z>(faces.z);
            }
        }

        template <int order = 2, detail::ProjectionView<Domain, axes, VectorLayout::Cell> Cells, detail::ProjectionVelocity<Domain, axes, VectorLayout::MAC> Faces>
            requires detail::ProjectionTransfer<order, axes>
        void reconstruct_faces(Cells cells, Faces faces, const BoundaryValues<float>& values, cuda::stream_ref stream) const {
            detail::reconstruct_faces<order><<<blocks, threads, 0, stream.get()>>>(cells, faces, boundary.fixed, boundary.velocity_values(values));
        }

        template <detail::ProjectionOperator<Domain, axes> Op, detail::ProjectionView<Domain, axes, VectorLayout::MAC> Faces,
                  detail::PoissonCell<Domain, axes, true> Write, detail::ProjectionTarget<Domain, axes> Target = std::nullptr_t>
        void build_rhs(const Op& op, Faces faces, Write rhs, const BoundaryValues<float>& values, cuda::stream_ref stream, Target target = nullptr) const {
            detail::projection_rhs<<<blocks, threads, 0, stream.get()>>>(op, faces, rhs, boundary.pressure_values(values), target);
        }

        template <detail::ProjectionOperator<Domain, axes> Op, detail::ProjectionVelocity<Domain, axes, VectorLayout::MAC> Faces,
                  detail::PoissonCell<Domain, axes> Read, typename Status = std::nullptr_t>
        void correct_faces(const Op& op, Faces faces, Read phi, const BoundaryValues<float>& values, cuda::stream_ref stream, Status status = nullptr) const {
            detail::correct_velocity<2><<<blocks, threads, 0, stream.get()>>>(op, nullptr, faces, phi, boundary.pressure_values(values), status);
        }

        template <int order = 2, detail::ProjectionOperator<Domain, axes> Op, detail::ProjectionVelocity<Domain, axes, VectorLayout::Cell> Cells,
                  detail::ProjectionVelocity<Domain, axes, VectorLayout::MAC> Faces, detail::PoissonCell<Domain, axes> Read, typename Status = std::nullptr_t>
            requires detail::ProjectionTransfer<order, axes>
        void correct_cells(const Op& op, Cells cells, Faces faces, Read phi, const BoundaryValues<float>& values, cuda::stream_ref stream, Status status = nullptr) const {
            detail::correct_velocity<order><<<blocks, threads, 0, stream.get()>>>(op, cells, faces, phi, boundary.pressure_values(values), status);
        }

        template <detail::ProjectionVelocity<Domain, axes, VectorLayout::MAC> Faces, typename Rhs, typename Potential,
                  detail::ProjectionOperator<Domain, axes> Op, typename Launch, detail::ProjectionTarget<Domain, axes> Target = std::nullptr_t>
        auto project_faces(Faces faces, Rhs& rhs, Potential& phi, const PressureSolve<Op, Launch>& solver,
                           const BoundaryValues<float>& values = {}, Target target = nullptr) const {
            prepare_faces(faces, values, solver.stream);
            build_rhs(solver.op, faces, rhs.write_view(), values, solver.stream, target);
            return solver.execute(rhs.read_view(), phi, [&](auto status) {
                correct_faces(solver.op, faces, phi.read_view(), values, solver.stream, status);
            });
        }

        template <int order = 2, FacePrediction prediction = FacePrediction::Reconstruct, detail::ProjectionVelocity<Domain, axes, VectorLayout::Cell> Cells,
                  detail::ProjectionVelocity<Domain, axes, VectorLayout::MAC> Faces, typename Rhs, typename Potential,
                  detail::ProjectionOperator<Domain, axes> Op, typename Launch, detail::ProjectionTarget<Domain, axes> Target = std::nullptr_t>
            requires detail::ProjectionTransfer<order, axes>
        auto project_cells(Cells cells, Faces faces, Rhs& rhs, Potential& phi, const PressureSolve<Op, Launch>& solver,
                           const BoundaryValues<float>& values = {}, Target target = nullptr) const {
            if constexpr (prediction == FacePrediction::Provided) prepare_faces(faces, values, solver.stream);
            else reconstruct_faces<order>(cells, faces, values, solver.stream);
            build_rhs(solver.op, faces, rhs.write_view(), values, solver.stream, target);
            return solver.execute(rhs.read_view(), phi, [&](auto status) {
                correct_cells<order>(solver.op, cells, faces, phi.read_view(), values, solver.stream, status);
            });
        }

    private:
        static constexpr auto n = Domain::resolution;
        static constexpr auto threads = detail::projection_threads;
        static constexpr dim3 blocks{(n.x + threads.x - 1) / threads.x, (n.y + threads.y - 1) / threads.y, (n.z + threads.z - 1) / threads.z};
    };

    template <typename GridType>
    struct PeriodicProjection {
        using Domain = GridType;
        using Potential = Field<Domain, FP32, Location::Cell, Storage::Linear, PeriodicAxes::XYZ>;
        using Project = Projection<Domain, PeriodicAxes::XYZ>;

        cuda::stream_ref stream;
        PeriodicPoisson<Domain> poisson;
        Potential phi;
        cuda::buffer<std::byte, cuda::mr::device_accessible> workspace;

        PeriodicProjection(cuda::stream_ref stream, cuda::device_memory_pool& pool)
            : stream(stream), poisson(stream, pool), phi(stream, pool),
              workspace(cuda::make_buffer<std::byte>(stream, pool.as_ref(), poisson.fft.byte_count, cuda::no_init)) {
            poisson.fft.bind(workspace.data());
        }

        template <int accuracy, typename Faces, detail::ProjectionTarget<Domain, PeriodicAxes::XYZ> Target = std::nullptr_t>
        void project_faces(Faces faces, Target target = nullptr) {
            project_faces<accuracy>(faces, phi, target);
        }

        template <int accuracy, typename Faces, detail::ProjectionTarget<Domain, PeriodicAxes::XYZ> Target = std::nullptr_t>
            requires (accuracy == 2 || accuracy == 4)
        void project_faces(Faces faces, Potential& rhs, Target target = nullptr) {
            const auto solver = Project::bind_fft(Matrix<accuracy>{}, poisson);
            Project{}.project_faces(faces, rhs, phi, solver, {}, target);
        }

        template <int accuracy, int order, typename Cells, typename Faces, detail::ProjectionTarget<Domain, PeriodicAxes::XYZ> Target = std::nullptr_t>
        void project_cells(Cells cells, Faces faces, Target target = nullptr) {
            project_cells<accuracy, order>(cells, faces, phi, target);
        }

        template <int accuracy, int order, typename Cells, typename Faces, detail::ProjectionTarget<Domain, PeriodicAxes::XYZ> Target = std::nullptr_t>
            requires (accuracy == 2 || accuracy == 4)
        void project_cells(Cells cells, Faces faces, Potential& rhs, Target target = nullptr) {
            const auto solver = Project::bind_fft(Matrix<accuracy>{}, poisson);
            Project{}.template project_cells<order>(cells, faces, rhs, phi, solver, {}, target);
        }

        template <int accuracy>
        using Matrix = PoissonOperator<Domain, PeriodicAxes::XYZ, accuracy == 2 ? PoissonStencil::Second : PoissonStencil::DivGrad4>;
    };
}
#endif
