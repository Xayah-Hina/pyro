#ifndef PYRO_SOLVER_NUMERICS_LINEAR_MULTIGRID_CUH
#define PYRO_SOLVER_NUMERICS_LINEAR_MULTIGRID_CUH
#include "relaxation.cuh"
#include "solver/core/block.cuh"
#include "solver/core/memory.cuh"
#include "solver/core/reduction.cuh"
#include "solver/grid/boundary.cuh"
#include "solver/grid/control_volume.cuh"
#include "solver/grid/field.cuh"
#include "solver/grid/grid.cuh"
#include "solver/grid/types.cuh"
#include "solver/numerics/types.cuh"
#include "system.cuh"
#include <array>
#include <cstddef>
#include <cuda/cmath>
#include <cuda/launch>
#include <cuda/std/array>
#include <cuda/std/cmath>
#include <cuda/stream>
#include <tuple>
#include <type_traits>
#include <utility>

namespace pyro {
    enum struct IntergridMethod : unsigned char { PiecewiseConstant, Trilinear };

    namespace detail {
        template <typename Fine, typename Coarse>
        concept AdjacentGrids = Fine::resolution.x == 2 * Coarse::resolution.x && Fine::resolution.y == 2 * Coarse::resolution.y && Fine::resolution.z == 2 * Coarse::resolution.z && Fine::spacing.x * 2 == Coarse::spacing.x && Fine::spacing.y * 2 == Coarse::spacing.y && Fine::spacing.z * 2 == Coarse::spacing.z && Fine::origin.x == Coarse::origin.x && Fine::origin.y == Coarse::origin.y && Fine::origin.z == Coarse::origin.z;

        template <bool restrict_to_coarse, typename Scheme, typename Read, typename Write, typename Add, typename Guard>
        __global__ void intergrid_samples(Block3D::Config config, Scheme transfer, Read src, Write dst, Add add, Guard enabled) {
            if constexpr (!std::is_null_pointer_v<Guard>)
                if (!*enabled) return;
            constexpr auto n = Write::Lattice::active_box.extent;
            const int3 index = cuda::gpu_thread.index_as<int>(cuda::grid, config);
            if (!Block3D::contains(index, n)) return;
            float value = transfer.template gather<restrict_to_coarse>(src, index);
            if constexpr (!std::is_null_pointer_v<Add>) value += add.load(index);
            dst.store(index, value);
        }
    }

    template <typename Fine, typename Coarse, IntergridMethod method, Location site>
        requires detail::AdjacentGrids<Fine, Coarse> && (site == Location::Cell || (site == Location::Vertex && method == IntergridMethod::Trilinear))
    struct Intergrid {
        static constexpr bool linear = method == IntergridMethod::Trilinear;

        constexpr explicit Intergrid(const BoundaryConditions& conditions) {
            if constexpr (site == Location::Vertex) {
                for (int i = 0; i < 6; ++i)
                    if (conditions.at(Axis(i / 2), Side(i % 2)).prescribed()) fixed |= 1u << i;
            } else if constexpr (linear) {
                constexpr auto h = Coarse::spacing;
                constexpr float distance[]{.5f * h.x, .5f * h.y, .5f * h.z};
                for (int i = 0; i < 6; ++i) {
                    const auto face = conditions.at(static_cast<Axis>(i / 2), static_cast<Side>(i % 2));
                    scale[i]        = face.affine(distance[i / 2], 0.f).scale;
                }
            }
        }

        template <bool restrict_to_coarse, typename Read>
        __device__ float gather(Read src, int3 index) const {
            if constexpr (site == Location::Vertex) {
                constexpr auto n     = restrict_to_coarse ? Coarse::resolution : Fine::resolution;
                const auto p         = index;
                const unsigned sides = (p.x == 0) | ((p.x == n.x) << 1) | ((p.y == 0) << 2) | ((p.y == n.y) << 3) | ((p.z == 0) << 4) | ((p.z == n.z) << 5);
                if (sides & fixed) return 0.f;
                if constexpr (restrict_to_coarse) {
                    constexpr auto n = Read::Lattice::active_box.extent;
                    float sum        = 0.f;
#pragma unroll
                    for (int z = -1; z <= 1; ++z) {
#pragma unroll
                        for (int y = -1; y <= 1; ++y) {
#pragma unroll
                            for (int x = -1; x <= 1; ++x) {
                                const int3 q{2 * p.x + x, 2 * p.y + y, 2 * p.z + z};
                                if (unsigned(q.x) >= n.x || unsigned(q.y) >= n.y || unsigned(q.z) >= n.z) continue;
                                sum += (x ? .5f : 1.f) * (y ? .5f : 1.f) * (z ? .5f : 1.f) * src.load(q);
                            }
                        }
                    }
                    return .125f * sum;
                } else {
                    float sum = 0.f;
                    for (int k = p.z / 2; k <= (p.z + 1) / 2; ++k)
                        for (int j = p.y / 2; j <= (p.y + 1) / 2; ++j)
                            for (int i = p.x / 2; i <= (p.x + 1) / 2; ++i) sum += src.load({i, j, k});
                    const int count = 1 << ((p.x & 1) + (p.y & 1) + (p.z & 1));
                    return sum / count;
                }
            } else return line<restrict_to_coarse, Axis::Z>(index.z, [&](int k) { return line<restrict_to_coarse, Axis::Y>(index.y, [&](int j) { return line<restrict_to_coarse, Axis::X>(index.x, [&](int i) { return src.load(i, j, k); }); }); });
        }

        template <detail::LinearVector<Fine, site, false> Read, detail::LinearVector<Coarse, site, true> Write, typename Guard>
        void restrict_residual(Read fine, Write coarse, cuda::stream_ref stream, Guard enabled) const {
            launch<true>(fine, coarse, nullptr, stream, enabled);
        }

        template <detail::LinearVector<Coarse, site, false> Read, detail::LinearVector<Fine, site, true> Write>
        void prolong(Read coarse, Write fine, cuda::stream_ref stream) const {
            launch<false>(coarse, fine, nullptr, stream, nullptr);
        }

        template <detail::LinearVector<Coarse, site, false> Read, detail::LinearVector<Fine, site, false> Add, detail::LinearVector<Fine, site, true> Write, typename Guard>
        void prolong_add(Read coarse, Add src, Write dst, cuda::stream_ref stream, Guard enabled) const {
            launch<false>(coarse, dst, src, stream, enabled);
        }

    private:
        unsigned fixed{};
        cuda::std::array<float, linear && site == Location::Cell ? 6 : 0> scale{};

        template <bool restrict_to_coarse, Axis axis, typename Read>
        __device__ float line(int i, const Read& read) const {
            if constexpr (!linear) {
                if constexpr (restrict_to_coarse) return .5f * (read(2 * i) + read(2 * i + 1));
                else return read(i / 2);
            } else {
                using Geometry      = FieldAxis<Field<std::conditional_t<restrict_to_coarse, Fine, Coarse>, FP32, Location::Cell, Storage::Linear, NoGhost>, axis>;
                const auto neighbor = [&](int j) {
                    constexpr int n    = Geometry::length;
                    constexpr int low  = 2 * static_cast<int>(axis);
                    const float weight = j < 0 ? scale[low] : j == n ? scale[low + 1] : 1.f;
                    return weight * read(j < 0 ? 0 : j == n ? n - 1 : j);
                };
                if constexpr (restrict_to_coarse) {
                    const float inner = read(2 * i) + read(2 * i + 1);
                    const float outer = neighbor(2 * i - 1) + neighbor(2 * i + 2);
                    return .125f * fmaf(3.f, inner, outer);
                } else {
                    const int center = i / 2;
                    return .25f * fmaf(3.f, read(center), neighbor(center + ((i & 1) ? 1 : -1)));
                }
            }
        }

        template <bool restrict_to_coarse, typename Read, typename Write, typename Add, typename Guard>
        void launch(Read src, Write dst, Add add, cuda::stream_ref stream, Guard enabled) const {
            constexpr auto config = Block3D::config(Write::Lattice::active_box.extent);
            cuda::launch(stream, config, detail::intergrid_samples<restrict_to_coarse, Intergrid, Read, Write, Add, Guard>, *this, src, dst, add, enabled);
        }
    };

    namespace detail {
        template <typename Read>
        struct SolutionStatus {
            using Partial = unsigned;
            Read solution;
            bool preserve;

            __device__ void accumulate(unsigned& invalid, unsigned i) const { invalid += !cuda::std::isfinite(solution.load(ControlVolume<typename Read::Lattice>::index(i))); }

            __device__ void finish(unsigned invalid, SolveStatus& status) const {
                if (!preserve || status == SolveStatus::Success) status = invalid ? SolveStatus::Breakdown : SolveStatus::Success;
            }
        };

        template <bool zero>
        struct InitializeSolution {
            template <typename Matrix, typename Rhs, typename Write>
            __device__ static void run(int3 p, Matrix op, Rhs rhs, Write dst) {
                if (op.prescribed(p)) return dst.store(p, rhs.load(p));
                if constexpr (zero) dst.store(p, 0.f);
            }
        };

        template <typename Domain, int level>
        struct CoarsePreset {
            static constexpr int ratio = 1 << level;
            static constexpr auto n    = Domain::resolution;
            static constexpr auto h    = Domain::spacing;
            static constexpr int3 resolution{n.x / ratio, n.y / ratio, n.z / ratio};
            static constexpr float3 origin = Domain::origin;
            static constexpr float3 spacing{h.x * ratio, h.y * ratio, h.z * ratio};
        };
    }

    template <typename Matrix, int levels, typename T = double, IntergridMethod interpolation = IntergridMethod::Trilinear, RelaxationMethod method = RelaxationMethod::WeightedJacobi, ColorMapping mapping = ColorMapping::CompactX>
        requires (levels >= 2 && levels < 31 && Matrix::constant_coefficient && method != RelaxationMethod::Jacobi) && (Matrix::site == Location::Cell || (method == RelaxationMethod::WeightedJacobi && interpolation == IntergridMethod::Trilinear))
    struct Multigrid {
        using Domain               = typename Matrix::Domain;
        using Smoother             = Relaxation<method>;
        static constexpr auto site = Matrix::site;
        template <int level>
        using Level = std::conditional_t<level == 0, Domain, Grid<detail::CoarsePreset<Domain, level>>>;
        template <int level>
        using Operator = typename Matrix::template Rebind<Level<level>>;
        template <int level>
        using Vector = typename Operator<level>::Vector;
        template <int level>
        using Modes                = typename Operator<level>::template Nullspace<T, 256, 4096>;
        static constexpr int ratio = 1 << (levels - 1);
        static_assert(Domain::resolution.x % ratio == 0 && Domain::resolution.y % ratio == 0 && Domain::resolution.z % ratio == 0);

        struct Smoothing {
            int sweeps       = 2;
            int coarse_steps = Smoother::jacobi ? 32 : 16;
            float omega      = method == RelaxationMethod::WeightedJacobi ? Matrix::jacobi_weight : 1.f;
        };

        struct Workspace {
            static constexpr std::size_t alignment = 128;
            static constexpr auto offsets          = []<std::size_t... i>(std::index_sequence<i...>) {
                constexpr std::array sizes{Vector<static_cast<int>(i)>::active_box.size()...};
                std::array<std::size_t, levels + 1> result{};
                for (int l = 0; l < levels; ++l) result[l + 1] = result[l] + (l ? 3 : 1) * cuda::round_up(sizes[l] * sizeof(float), alignment);
                return result;
            }(std::make_index_sequence<levels>{});
            static constexpr std::size_t scratch_bytes = Modes<0>::scratch_bytes;
            static constexpr std::size_t byte_count    = offsets.back() + scratch_bytes + 2 * sizeof(T);

            std::byte* storage;
            std::byte* scratch;
            T* rhs_mean;
            T* mean;
            explicit Workspace(std::byte* storage)
                : storage(storage),
                  scratch(storage + offsets.back()),
                  rhs_mean(reinterpret_cast<T*>(scratch + scratch_bytes)),
                  mean(rhs_mean + 1) {}
        };

        const Matrix op;
        const Smoothing smoothing;

        template <typename... Coefficient>
        constexpr Multigrid(const BoundaryConditions& conditions, Smoothing smoothing = {}, Coefficient... coefficient)
            : op(conditions, coefficient...),
              smoothing(smoothing),
              coarse(make_coarse(conditions, std::make_index_sequence<levels - 1>{}, coefficient...)) {}

        template <InitialGuess guess, detail::LinearVector<Domain, site, false> Rhs, detail::LinearSolution<Matrix> FieldType>
        void solve(Rhs rhs, FieldType& solution, Workspace work, int cycles, SolveStatus* status, cuda::stream_ref stream) const {
            constexpr bool zero = guess == InitialGuess::Zero;
            const auto dst      = solution.write_view();
            if (!cycles) {
                if constexpr (requires { op.prescribed(int3{}); }) ControlVolume<Vector<0>>::template launch<detail::InitializeSolution<zero>>(stream, op, rhs, dst);
                else if constexpr (zero) solution.fill(0.f, stream);
            }
            if (op.singular()) {
                if constexpr (Modes<0>::constant_only) {
                    if constexpr (!zero) Modes<0>::project_solution(dst, work.mean, work.scratch, stream, nullptr);
                    Modes<0>::project_residual(rhs, work.rhs_mean, work.scratch, stream, status);
                } else if constexpr (!zero) Modes<0>::project_solution(op, dst, work.scratch, stream);
            }
            for (int i = 0; i < cycles; ++i) {
                if (zero && i == 0) fine_cycle<true>(rhs, dst, work, stream, nullptr);
                else fine_cycle<false>(rhs, dst, work, stream, nullptr);
            }
            using Reduce = TransformReduce<Vector<0>::active_box.size(), 256, 4096>;
            Reduce::template apply<false>(detail::SolutionStatus<decltype(solution.read_view())>{solution.read_view(), Modes<0>::constant_only && op.singular()}, status, work.storage, stream, nullptr);
            if constexpr (!Modes<0>::constant_only)
                if (op.singular()) Modes<0>::project_solution(op, dst, work.scratch, stream, rhs, status);
        }

        template <detail::LinearVector<Domain, site, false> Rhs, detail::LinearVector<Domain, site, true> Write>
        void apply_preconditioner(Rhs residual, Write correction, Workspace work, cuda::stream_ref stream, auto enabled) const {
            if constexpr (Modes<0>::constant_only)
                if (op.singular()) Modes<0>::compute(residual, work.rhs_mean, work.scratch, stream, enabled);
            fine_cycle<true>(residual, correction, work, stream, enabled);
        }

        template <typename Rhs, typename Outer, typename Write>
            requires (Modes<0>::constant_only)
        void apply_preconditioner(detail::MeanFreeRhs<Rhs, Outer> residual, Write correction, Workspace work, cuda::stream_ref stream, auto enabled) const {
            cycle<0, true, true, true>(op, residual, correction, work, stream, enabled);
        }

    private:
        template <int level>
        struct CoarseLevel {
            Operator<level> op;
            Intergrid<Level<level - 1>, Level<level>, interpolation, site> transfer;
            template <typename... Coefficient>
            constexpr CoarseLevel(const BoundaryConditions& bc, Coefficient... coefficient)
                : op(bc, coefficient...),
                  transfer(bc) {}
        };
        template <std::size_t... i, typename... Coefficient>
        static constexpr auto make_coarse(const BoundaryConditions& bc, std::index_sequence<i...>, Coefficient... coefficient) -> std::tuple<CoarseLevel<static_cast<int>(i) + 1>...> {
            return {CoarseLevel<static_cast<int>(i) + 1>(bc, coefficient...)...};
        }
        const decltype(make_coarse({}, std::make_index_sequence<levels - 1>{})) coarse;

        template <bool zero, typename Rhs, typename Write>
        void fine_cycle(Rhs rhs, Write solution, Workspace work, cuda::stream_ref stream, auto enabled) const {
            if constexpr (Modes<0>::constant_only)
                if (op.singular()) return cycle<0, zero, true, false>(op, detail::MeanFreeRhs<Rhs, T>{rhs, work.rhs_mean}, solution, work, stream, enabled);
            cycle<0, zero, false, false>(op, rhs, solution, work, stream, enabled);
        }

        template <int level, bool zero, bool projected, bool defer_projection, typename Rhs, typename Write, typename Guard>
        void cycle(const Operator<level>& matrix, Rhs rhs, Write solution, Workspace work, cuda::stream_ref stream, Guard enabled) const {
            const typename Write::FieldType::ReadView x{{solution.memory.data}};
            auto* temp = reinterpret_cast<float*>(work.storage + Workspace::offsets[level]);
            const typename Vector<level>::WriteView buffer{{temp}};
            const typename Vector<level>::ReadView saved{{temp}};
            const auto smoother = [&] {
                if constexpr (Smoother::weighted) return Smoother{smoothing.omega};
                else return Smoother{};
            }();
            const auto sweep = [&]<bool start_zero, SweepOrder order>(bool from_buffer) {
                if constexpr (Smoother::jacobi) {
                    if (from_buffer) smoother.template sweep<start_zero, SweepOrder::RedBlack, ColorMapping::CompactX>(matrix, rhs, saved, solution, stream, nullptr, enabled);
                    else smoother.template sweep<start_zero, SweepOrder::RedBlack, ColorMapping::CompactX>(matrix, rhs, x, buffer, stream, nullptr, enabled);
                } else smoother.template sweep<start_zero, order, mapping>(matrix, rhs, x, solution, stream, nullptr, enabled);
            };

            if constexpr (level == levels - 1) {
                if constexpr (Smoother::jacobi) {
                    const int steps = smoothing.coarse_steps;
                    sweep.template operator()<true, SweepOrder::RedBlack>(steps & 1);
                    for (int i = 1; i < steps; ++i) sweep.template operator()<false, SweepOrder::RedBlack>((steps - i) & 1);
                } else {
                    sweep.template operator()<true, SweepOrder::RedBlack>(false);
                    sweep.template operator()<false, SweepOrder::BlackRed>(false);
                    for (int i = 1; i < smoothing.coarse_steps; ++i) {
                        sweep.template operator()<false, SweepOrder::RedBlack>(false);
                        sweep.template operator()<false, SweepOrder::BlackRed>(false);
                    }
                }
            } else {
                const int steps = smoothing.sweeps;
                sweep.template operator()<zero, SweepOrder::RedBlack>(false);
                for (int i = 1; i < steps; ++i) sweep.template operator()<false, SweepOrder::RedBlack>(i & 1);

                if constexpr (!projected || Vector<level + 1>::active_box.size() > 1) {
                    const auto& child     = std::get<level>(coarse);
                    constexpr auto offset = Workspace::offsets[level + 1];
                    constexpr auto stride = (Workspace::offsets[level + 2] - offset) / 3;
                    auto* source          = reinterpret_cast<float*>(work.storage + offset + stride);
                    auto* error           = reinterpret_cast<float*>(work.storage + offset + 2 * stride);
                    const typename Vector<level + 1>::WriteView restricted{{source}};
                    const typename Vector<level + 1>::ReadView coarse_rhs{{source}};
                    const typename Vector<level + 1>::WriteView correction{{error}};
                    const typename Vector<level + 1>::ReadView coarse_error{{error}};
                    const bool in_buffer = Smoother::jacobi && (steps & 1);
                    if (in_buffer) {
                        matrix.residual(saved, rhs, solution, stream, enabled);
                        child.transfer.restrict_residual(x, restricted, stream, enabled);
                    } else {
                        matrix.residual(x, rhs, buffer, stream, enabled);
                        child.transfer.restrict_residual(saved, restricted, stream, enabled);
                    }
                    if constexpr (projected) Modes<level + 1>::project_solution(restricted, work.mean, work.scratch, stream, enabled);
                    else if constexpr (!Modes<0>::constant_only) {
                        if (child.op.singular()) Modes<level + 1>::project_residual(child.op, restricted, work.scratch, stream, nullptr, nullptr, enabled);
                    }
                    cycle<level + 1, true, projected, false>(child.op, coarse_rhs, correction, work, stream, enabled);

                    if (in_buffer) child.transfer.prolong_add(coarse_error, saved, buffer, stream, enabled);
                    else child.transfer.prolong_add(coarse_error, x, solution, stream, enabled);
                }
                for (int i = steps; i > 0; --i) sweep.template operator()<false, SweepOrder::BlackRed>(i & 1);
            }
            if constexpr (projected && !defer_projection) Modes<level>::project_solution(solution, work.mean, work.scratch, stream, enabled);
            else if constexpr (level > 0 && !Modes<0>::constant_only) {
                if (matrix.singular()) Modes<level>::project_solution(matrix, solution, work.scratch, stream, nullptr, nullptr, enabled);
            }
        }
    };
}
#endif
