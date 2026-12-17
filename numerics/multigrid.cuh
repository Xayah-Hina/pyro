#ifndef PYRO_NUMERICS_MULTIGRID_CUH
#define PYRO_NUMERICS_MULTIGRID_CUH
#include "intergrid.cuh"
#include "mean.cuh"
#include "relaxation.cuh"
#include <array>
#include <concepts>
#include <cstddef>
#include <cuda/std/cmath>
#include <cuda/stream>
#include <stdexcept>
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
            static constexpr float3 spacing{h.x * ratio, h.y * ratio, h.z * ratio};
        };
    }

    template <typename GridType, PeriodicAxes axes, int levels, IntergridMethod interpolation, RelaxationMethod method, typename Coefficient, typename T, ColorMapping mapping>
        requires (levels >= 2 && levels < 31) && (std::is_void_v<Coefficient> || std::same_as<Coefficient, float>) && (std::same_as<T, float> || std::same_as<T, double>) && (method != RelaxationMethod::Jacobi)
    struct Multigrid {
        using Domain                           = GridType;
        using Smoother                         = Relaxation<method>;
        static constexpr auto site             = Location::Cell;
        static constexpr PeriodicAxes periodic = axes;

        template <int level>
        using Level = std::conditional_t<level == 0, Domain, Grid<detail::CoarsePreset<Domain, level>>>;

        template <int level>
        using Operator = PoissonOperator<Level<level>, axes, PoissonStencil::Second, Coefficient>;

        template <int level>
        using Cell = Field<Level<level>, FP32, Location::Cell, Storage::Linear, axes, NoGhost>;

        template <int level>
        using Mean = CellMean<Level<level>, T, 256, 4096>;

        static constexpr int ratio = 1 << (levels - 1);
        static_assert(Domain::resolution.x % ratio == 0 && Domain::resolution.y % ratio == 0 && Domain::resolution.z % ratio == 0);
        static_assert(Smoother::jacobi || detail::RedBlackOperator<Operator<levels - 1>>);

        struct Smoothing {
            int sweeps       = 2;
            int coarse_steps = Smoother::jacobi ? 32 : 16;
            float omega      = method == RelaxationMethod::WeightedJacobi ? 2.f / 3.f : 1.f;
        };

        struct FixedBudget {
            int cycles;
        };

        struct Tolerance {
            T absolute, relative;
            int max_cycles, check_interval;
        };

        struct Report {
            SolveStatus status;
            int cycles;
            T rhs_mean, rhs_rms, initial_rms, true_rms, maximum_absolute;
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

        template <InitialGuess guess, detail::PoissonCell<Domain, axes, false> Rhs, detail::RelaxationField<Operator<0>> FieldType>
        void solve_fixed(Rhs rhs, FieldType& solution, Workspace work, FixedBudget budget, Report* report, cuda::stream_ref stream) const {
            solve<guess>(rhs, solution.write_view(), work, budget, report, nullptr, stream);
        }

        template <InitialGuess guess, detail::PoissonCell<Domain, axes, false> Rhs, detail::RelaxationField<Operator<0>> FieldType>
        void solve_until(Rhs rhs, FieldType& solution, Workspace work, Tolerance budget, Report& host, cuda::stream_ref stream) const {
            solve<guess>(rhs, solution.write_view(), work, budget, work.report, &host, stream);
        }

        template <InitialGuess guess, detail::PoissonCell<Domain, axes, false> Rhs, detail::RelaxationField<Operator<0>> FieldType>
        [[nodiscard]] Report solve_until(Rhs rhs, FieldType& solution, Workspace work, Tolerance budget, cuda::stream_ref stream) const {
            Report host{};
            solve_until<guess>(rhs, solution, work, budget, host, stream);
            return host;
        }

        template <detail::PoissonCell<Domain, axes, false> Rhs, detail::PoissonCell<Domain, axes, true> Write, typename Guard>
        void apply_preconditioner(Rhs residual, Write correction, Workspace work, cuda::stream_ref stream, Guard enabled) const {
            if (op.has_constant_nullspace) Mean<0>::compute(residual, &work.report->rhs_mean, work.scratch, stream, enabled);
            fine_cycle<true>(residual, correction, work, &work.report->rhs_mean, stream, enabled);
        }

        template <detail::PoissonCell<Domain, axes, false> Rhs, typename Outer, detail::PoissonCell<Domain, axes, true> Write, typename Guard>
        void apply_preconditioner(detail::ProjectedRhs<Rhs, Outer> residual, Write correction, Workspace work, cuda::stream_ref stream, Guard enabled) const {
            cycle<0, true, true, true>(op, residual, correction, work, stream, enabled);
        }

        struct Statistics {
            T rhs{}, rhs_squared{}, squared{}, peak{};

            __device__ void operator+=(const Statistics& other) {
                rhs += other.rhs;
                rhs_squared += other.rhs_squared;
                squared += other.squared;
                peak = cuda::std::fmax(peak, other.peak);
            }
        };

        template <bool initial, bool zero, typename Rhs, typename Write>
        struct Inspect {
            using Partial = Statistics;
            Operator<0> matrix;
            Rhs rhs;
            Write solution;
            int cycles;
            T absolute, relative;
            bool tolerance, last;

            __device__ void accumulate(Partial& sum, unsigned i) const {
                const int3 index = Mean<0>::index(i);
                const float b    = rhs.load(index);
                if constexpr (initial) {
                    sum.rhs += T(b);
                    sum.rhs_squared += T(b) * T(b);
                }
                float r = b;
                if constexpr (zero) {
                    if (tolerance || last) solution.store(index, 0.f);
                } else {
                    const typename Write::FieldType::ReadView x{{solution.memory.data}};
                    r -= matrix.apply(x, index);
                }
                sum.squared += T(r) * T(r);
                sum.peak = cuda::std::fmax(sum.peak, cuda::std::abs(T(r)));
            }

            __device__ void finish(const Partial& sum, Report& report) const {
                constexpr T count       = T(Mean<0>::count);
                report.cycles           = cycles;
                report.true_rms         = cuda::std::sqrt(sum.squared / count);
                report.maximum_absolute = sum.peak;
                if constexpr (initial) {
                    report.rhs_mean    = sum.rhs / count;
                    report.rhs_rms     = cuda::std::sqrt(sum.rhs_squared / count);
                    report.initial_rms = report.true_rms;
                }
                const T threshold = cuda::std::fmax(absolute, relative * report.rhs_rms);
                if (!cuda::std::isfinite(report.true_rms) || !cuda::std::isfinite(report.rhs_rms)) report.status = SolveStatus::Breakdown;
                else if (matrix.has_constant_nullspace && tolerance && cuda::std::abs(report.rhs_mean) > threshold) report.status = SolveStatus::IncompatibleRhs;
                else if (report.true_rms <= threshold) report.status = SolveStatus::Converged;
                else if (last) report.status = tolerance ? SolveStatus::IterationLimit : SolveStatus::BudgetReached;
                else report.status = SolveStatus::Running;
            }
        };

    private:
        template <int level>
        struct CoarseLevel {
            Operator<level> op;
            Intergrid<Level<level - 1>, Level<level>, axes, interpolation> transfer;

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
        void fine_cycle(Rhs rhs, Write solution, Workspace work, const T* rhs_mean, cuda::stream_ref stream, Guard enabled) const {
            const auto projected = [&] { cycle<0, zero, true, false>(op, detail::ProjectedRhs<Rhs, T>{rhs, rhs_mean}, solution, work, stream, enabled); };
            if constexpr (axes == PeriodicAxes::XYZ) projected();
            else if (op.has_constant_nullspace) projected();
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

        template <InitialGuess guess, typename Rhs, typename Write, typename Budget>
        void solve(Rhs rhs, Write solution, Workspace work, Budget budget, Report* report, Report* host, cuda::stream_ref stream) const {
            constexpr bool tolerance = std::same_as<Budget, Tolerance>;
            constexpr bool zero      = guess == InitialGuess::Zero;
            int limit;
            T absolute{}, relative{};
            if constexpr (tolerance) {
                limit    = budget.max_cycles;
                absolute = budget.absolute;
                relative = budget.relative;
            } else limit = budget.cycles;

            const auto inspect = [&]<bool initial>(int cycles) {
                Mean<0>::Reduce::template apply<false>(Inspect < initial, initial && zero, Rhs, Write > {op, rhs, solution, cycles, absolute, relative, tolerance, cycles == limit}, report, work.scratch, stream, nullptr);
                if constexpr (tolerance) {
                    const auto error = cudaMemcpyAsync(host, report, sizeof(Report), cudaMemcpyDeviceToHost, stream.get());
                    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
                    stream.sync();
                    return host->status != SolveStatus::Running;
                } else return false;
            };
            if constexpr (!zero)
                if (op.has_constant_nullspace) Mean<0>::remove(solution, work.mean, work.scratch, stream, nullptr);
            if (inspect.template operator()<true>(0)) return;
            for (int i = 0; i < limit; ++i) {
                if (zero && i == 0) fine_cycle<true>(rhs, solution, work, &report->rhs_mean, stream, nullptr);
                else fine_cycle<false>(rhs, solution, work, &report->rhs_mean, stream, nullptr);
                if constexpr (tolerance)
                    if (i + 1 < limit && (i + 1) % budget.check_interval != 0) continue;
                if constexpr (!tolerance)
                    if (i + 1 < limit) continue;
                if (inspect.template operator()<false>(i + 1)) return;
            }
        }
    };

    template <typename GridType, PeriodicAxes axes, int levels, IntergridMethod interpolation, RelaxationMethod method, typename Coefficient, typename T, ColorMapping mapping>
        requires (levels >= 2 && levels < 31) && (std::is_void_v<Coefficient> || std::same_as<Coefficient, float>) && (std::same_as<T, float> || std::same_as<T, double>) && (method != RelaxationMethod::Jacobi)
    struct Multigrid<GridType, axes, levels, interpolation, method, Coefficient, T, mapping>::Workspace {
        static constexpr std::size_t alignment                       = 128;
        static constexpr std::array<std::size_t, levels + 1> offsets = [] {
            std::array<std::size_t, levels + 1> result{};
            std::size_t bytes = Mean<0>::count * sizeof(float);
            for (int i = 0; i < levels; ++i) {
                const auto stride = (bytes + alignment - 1) / alignment * alignment;
                result[i + 1]     = result[i] + (i == 0 ? 1 : 3) * stride;
                bytes /= 8;
            }
            return result;
        }();
        static constexpr std::size_t vector_bytes  = offsets.back();
        static constexpr std::size_t scratch_bytes = Mean<0>::Reduce::template byte_count<Statistics>;
        static constexpr std::size_t byte_count    = vector_bytes + scratch_bytes + sizeof(Report) + sizeof(T);

        std::byte* storage;
        std::byte* scratch;
        Report* report;
        T* mean;

        explicit Workspace(std::byte* storage)
            : storage(storage),
              scratch(storage + vector_bytes),
              report(reinterpret_cast<Report*>(scratch + scratch_bytes)),
              mean(reinterpret_cast<T*>(report + 1)) {}
    };
}
#endif
