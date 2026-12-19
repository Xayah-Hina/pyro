#ifndef PYRO_SOLVER_NUMERICS_LINEAR_MULTIGRID_CUH
#define PYRO_SOLVER_NUMERICS_LINEAR_MULTIGRID_CUH
#include "intergrid.cuh"
#include "mean.cuh"
#include "poisson.cuh"
#include "relaxation.cuh"
#include "solver/grid/types.cuh"
#include "solver/numerics/types.cuh"
#include <array>
#include <concepts>
#include <cstddef>
#include <cuda/cmath>
#include <cuda/std/cmath>
#include <cuda/stream>
#include <tuple>
#include <type_traits>
#include <utility>

namespace pyro {
    namespace detail {
        template <typename Domain, int level>
        struct CoarsePreset {
            static constexpr int ratio = 1 << level;
            static constexpr auto n    = Domain::resolution;
            static constexpr auto h    = Domain::spacing;
            static constexpr int3 resolution{n.x / ratio, n.y / ratio, n.z / ratio};
            static constexpr float3 origin = Domain::origin;
            static constexpr float3 spacing{h.x * ratio, h.y* ratio, h.z* ratio};
        };
    }

    template <typename GridType, int levels, IntergridMethod interpolation, RelaxationMethod method, typename Coefficient, typename T, ColorMapping mapping>
        requires (levels >= 2 && levels < 31) && (std::is_void_v<Coefficient> || std::same_as<Coefficient, float>) && (std::same_as<T, float> || std::same_as<T, double>) && (method != RelaxationMethod::Jacobi)
    struct Multigrid {
        using Domain               = GridType;
        using Smoother             = Relaxation<method>;
        static constexpr auto site = Location::Cell;

        template <int level>
        using Level = std::conditional_t<level == 0, Domain, Grid<detail::CoarsePreset<Domain, level>>>;

        template <int level>
        using Operator = PoissonOperator<Level<level>, Coefficient>;

        template <int level>
        using Cell = Field<Level<level>, FP32, Location::Cell, Storage::Linear, NoGhost>;

        template <int level>
        using Mean = CellMean<Level<level>, T, 256, 4096>;

        static constexpr int ratio = 1 << (levels - 1);
        static_assert(Domain::resolution.x % ratio == 0 && Domain::resolution.y % ratio == 0 && Domain::resolution.z % ratio == 0);

        struct Smoothing {
            int sweeps       = 2;
            int coarse_steps = Smoother::jacobi ? 32 : 16;
            float omega      = method == RelaxationMethod::WeightedJacobi ? 2.f / 3.f : 1.f;
        };

        struct Workspace;

        const Operator<0> op;
        const Smoothing smoothing;

        constexpr explicit Multigrid(const BoundaryConditions& conditions, Smoothing smoothing)
            requires std::is_void_v<Coefficient>
            : op(conditions),
              smoothing(smoothing),
              coarse(make_coarse(conditions, typename Operator<0>::Beta{}, std::make_index_sequence<levels - 1>{})) {}

        constexpr Multigrid(const BoundaryConditions& conditions, float beta, Smoothing smoothing)
            requires std::same_as<Coefficient, float>
            : op(conditions, beta),
              smoothing(smoothing),
              coarse(make_coarse(conditions, beta, std::make_index_sequence<levels - 1>{})) {}

        template <InitialGuess guess, detail::PoissonCell<Domain, false> Rhs, detail::RelaxationField<Operator<0>> FieldType>
        void solve(Rhs rhs, FieldType& solution, Workspace work, int cycles, SolveStatus* status, cuda::stream_ref stream) const {
            constexpr bool zero = guess == InitialGuess::Zero;
            const auto dst      = solution.write_view();
            if constexpr (zero)
                if (cycles == 0) solution.fill(0.f, stream);
            if (op.has_constant_nullspace) {
                if constexpr (!zero) Mean<0>::remove(dst, work.mean, work.scratch, stream, nullptr);
                Mean<0>::compute(rhs, work.rhs_mean, work.scratch, stream, nullptr);
            }
            for (int i = 0; i < cycles; ++i) {
                if (zero && i == 0) fine_cycle<true>(rhs, dst, work, stream, nullptr);
                else fine_cycle<false>(rhs, dst, work, stream, nullptr);
            }
            Mean<0>::Reduce::template apply<false>(SolutionStatus<decltype(solution.read_view())>{solution.read_view()}, status, work.scratch, stream, nullptr);
        }

        template <detail::PoissonCell<Domain, false> Rhs, detail::PoissonCell<Domain, true> Write, typename Guard>
        void apply_preconditioner(Rhs residual, Write correction, Workspace work, cuda::stream_ref stream, Guard enabled) const {
            if (op.has_constant_nullspace) Mean<0>::compute(residual, work.rhs_mean, work.scratch, stream, enabled);
            fine_cycle<true>(residual, correction, work, stream, enabled);
        }

        template <detail::PoissonCell<Domain, false> Rhs, typename Outer, detail::PoissonCell<Domain, true> Write, typename Guard>
        void apply_preconditioner(detail::ProjectedRhs<Rhs, Outer> residual, Write correction, Workspace work, cuda::stream_ref stream, Guard enabled) const {
            cycle<0, true, true, true>(op, residual, correction, work, stream, enabled);
        }

    private:
        template <typename Read>
        struct SolutionStatus {
            using Partial = unsigned;
            Read solution;

            __device__ void accumulate(unsigned& invalid, unsigned i) const { invalid += !cuda::std::isfinite(solution.load(Mean<0>::index(i))); }

            __device__ void finish(unsigned invalid, SolveStatus& status) const { status = invalid ? SolveStatus::Breakdown : SolveStatus::Success; }
        };

        template <int level>
        struct CoarseLevel {
            Operator<level> op;
            Intergrid<Level<level - 1>, Level<level>, interpolation> transfer;

            constexpr CoarseLevel(const BoundaryConditions& conditions, typename Operator<0>::Beta beta)
                : op(conditions, beta),
                  transfer(conditions) {}
        };

        template <std::size_t... i>
        static constexpr auto make_coarse(const BoundaryConditions& conditions, typename Operator<0>::Beta beta, std::index_sequence<i...>) {
            return std::tuple{CoarseLevel<static_cast<int>(i) + 1>{conditions, beta}...};
        }

        const decltype(make_coarse({}, typename Operator<0>::Beta{}, std::make_index_sequence<levels - 1>{})) coarse;

        template <bool zero, typename Rhs, typename Write, typename Guard>
        void fine_cycle(Rhs rhs, Write solution, Workspace work, cuda::stream_ref stream, Guard enabled) const {
            if (op.has_constant_nullspace) cycle<0, zero, true, false>(op, detail::ProjectedRhs<Rhs, T>{rhs, work.rhs_mean}, solution, work, stream, enabled);
            else cycle<0, zero, false, false>(op, rhs, solution, work, stream, enabled);
        }

        template <int level, bool zero, bool projected, bool defer_projection, typename Rhs, typename Write, typename Guard>
        void cycle(const Operator<level>& matrix, Rhs rhs, Write solution, Workspace work, cuda::stream_ref stream, Guard enabled) const {
            const typename Write::FieldType::ReadView x{{solution.memory.data}};
            auto* temp = reinterpret_cast<float*>(work.storage + Workspace::offsets[level]);
            const typename Cell<level>::WriteView buffer{{temp}};
            const typename Cell<level>::ReadView saved{{temp}};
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

                if constexpr (!projected || Mean<level + 1>::count > 1) {
                    const auto& child     = std::get<level>(coarse);
                    constexpr auto offset = Workspace::offsets[level + 1];
                    constexpr auto stride = (Workspace::offsets[level + 2] - offset) / 3;
                    auto* source          = reinterpret_cast<float*>(work.storage + offset + stride);
                    auto* error           = reinterpret_cast<float*>(work.storage + offset + 2 * stride);
                    const typename Cell<level + 1>::WriteView restricted{{source}};
                    const typename Cell<level + 1>::ReadView coarse_rhs{{source}};
                    const typename Cell<level + 1>::WriteView correction{{error}};
                    const typename Cell<level + 1>::ReadView coarse_error{{error}};
                    const bool in_buffer = Smoother::jacobi && (steps & 1);
                    if (in_buffer) {
                        matrix.residual(saved, rhs, solution, stream, enabled);
                        child.transfer.restrict_residual(x, restricted, stream, enabled);
                    } else {
                        matrix.residual(x, rhs, buffer, stream, enabled);
                        child.transfer.restrict_residual(saved, restricted, stream, enabled);
                    }
                    if constexpr (projected) Mean<level + 1>::remove(restricted, work.mean, work.scratch, stream, enabled);
                    cycle<level + 1, true, projected, false>(child.op, coarse_rhs, correction, work, stream, enabled);

                    if (in_buffer) child.transfer.prolong_add(coarse_error, saved, buffer, stream, enabled);
                    else child.transfer.prolong_add(coarse_error, x, solution, stream, enabled);
                }
                for (int i = steps; i > 0; --i) sweep.template operator()<false, SweepOrder::BlackRed>(i & 1);
            }
            if constexpr (projected && !defer_projection) Mean<level>::remove(solution, work.mean, work.scratch, stream, enabled);
        }
    };

    template <typename GridType, int levels, IntergridMethod interpolation, RelaxationMethod method, typename Coefficient, typename T, ColorMapping mapping>
        requires (levels >= 2 && levels < 31) && (std::is_void_v<Coefficient> || std::same_as<Coefficient, float>) && (std::same_as<T, float> || std::same_as<T, double>) && (method != RelaxationMethod::Jacobi)
    struct Multigrid<GridType, levels, interpolation, method, Coefficient, T, mapping>::Workspace {
        static constexpr std::size_t alignment                       = 128;
        static constexpr std::array<std::size_t, levels + 1> offsets = [] {
            std::array<std::size_t, levels + 1> result{};
            std::size_t bytes = Mean<0>::count * sizeof(float);
            for (int i = 0; i < levels; ++i) {
                const auto stride = cuda::round_up(bytes, alignment);
                result[i + 1]     = result[i] + (i == 0 ? 1 : 3) * stride;
                bytes /= 8;
            }
            return result;
        }();
        static constexpr std::size_t vector_bytes  = offsets.back();
        static constexpr std::size_t scratch_bytes = Mean<0>::scratch_bytes;
        static constexpr std::size_t byte_count    = vector_bytes + scratch_bytes + 2 * sizeof(T);

        std::byte* storage;
        std::byte* scratch;
        T* rhs_mean;
        T* mean;

        explicit Workspace(std::byte* storage)
            : storage(storage),
              scratch(storage + vector_bytes),
              rhs_mean(reinterpret_cast<T*>(scratch + scratch_bytes)),
              mean(rhs_mean + 1) {}
    };
}
#endif
