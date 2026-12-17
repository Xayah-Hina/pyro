#ifndef PYRO_NUMERICS_KRYLOV_CUH
#define PYRO_NUMERICS_KRYLOV_CUH
#include "types.cuh"
#include "../grid/control_volume.cuh"
#include "mean.cuh"
#include "poisson.cuh"
#include <algorithm>
#include <concepts>
#include <cstddef>
#include <cuda/buffer>
#include <cuda/std/cmath>
#include <cuda/stream>
#include <stdexcept>
#include <type_traits>

namespace pyro {
    enum struct MultigridProjection : unsigned char { Fused, Separate };

    struct FixedBudget {
        int iterations;
        int restart_interval = 0;
    };

    template <typename T>
    struct Tolerance {
        T absolute;
        T relative;
        int max_iterations;
        int check_interval;
        int restart_interval = 0;
    };

    template <typename T>
    struct SolveReport {
        SolveStatus status;
        int iterations;
        int restarts;
        int preconditioner_applications;
        T rhs_mean, rhs_rms, initial_rms, recursive_rms, true_rms, maximum_absolute;
    };

    namespace detail {
        template <typename View, typename Domain, PeriodicAxes axes, Location site, bool writable>
        concept KrylovVector = FieldView<View, writable> && OnGrid<View, Domain, axes> && std::same_as<typename View::FieldType::Format, FP32> && (View::FieldType::location == site && View::FieldType::layout != Storage::Array);

        template <typename System, typename Domain, PeriodicAxes axes, KrylovMethod method, typename Field, typename Inverse, Location site>
        concept KrylovSystem = std::same_as<typename System::Domain, Domain> && (System::periodic == axes) && (System::site == site) && requires(Field& solution) {
            { solution.read_view() } -> KrylovVector<Domain, axes, site, false>;
            { solution.write_view() } -> KrylovVector<Domain, axes, site, true>;
        } && ((method == KrylovMethod::MGPCG && std::is_null_pointer_v<Inverse> && requires(System mg) {
            mg.op;
            typename System::Workspace;
        }) || (requires { System::stencil; } && (((method == KrylovMethod::CG || method == KrylovMethod::DiagonalPCG) && std::is_null_pointer_v<Inverse>) || (method == KrylovMethod::CachedDiagonalPCG && KrylovVector<Inverse, Domain, axes, site, false>) )));

        template <unsigned count, bool projected, bool reset, bool eager, typename State>
        __global__ void krylov_direction(float* direction, const float* z, const State* state) {
            const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= count) return;
            if (!state->active() && !(eager && state->report.status == SolveStatus::Converged)) return;
            float value = z[i];
            if constexpr (projected) value = static_cast<float>(value - state->z_mean);
            if constexpr (!reset) {
                float previous = direction[i];
                if constexpr (projected) previous = static_cast<float>(previous - state->direction_mean);
                value = fmaf(static_cast<float>(state->beta), previous, value);
            }
            direction[i] = value;
        }
    }

    template <typename Domain, PeriodicAxes axes, typename T, int threads, unsigned block_limit, Location site>
        requires (std::same_as<T, float> || std::same_as<T, double>)
    struct Krylov {
        using Report = SolveReport<T>;

        struct Workspace;

        template <typename MG>
        struct MultigridWorkspace {
            static constexpr std::size_t alignment  = std::max(Workspace::alignment, MG::Workspace::alignment);
            static constexpr std::size_t offset     = (Workspace::byte_count + MG::Workspace::alignment - 1) / MG::Workspace::alignment * MG::Workspace::alignment;
            static constexpr std::size_t byte_count = offset + MG::Workspace::byte_count;

            Workspace krylov;
            typename MG::Workspace multigrid;

            explicit MultigridWorkspace(std::byte* storage)
                : krylov(storage),
                  multigrid(storage + offset) {}
        };

        template <KrylovMethod method, typename System>
        using WorkspaceFor = std::conditional_t<method == KrylovMethod::MGPCG, MultigridWorkspace<System>, Workspace>;

        template <KrylovMethod method, InitialGuess guess, MultigridProjection projection, typename System, detail::KrylovVector<Domain, axes, site, false> Rhs, typename Field, typename Inverse>
            requires detail::KrylovSystem<System, Domain, axes, method, Field, Inverse, site>
        static void solve_fixed(const System& system, Rhs rhs, Field& solution, WorkspaceFor<method, System> work, FixedBudget budget, Report* report, cuda::stream_ref stream, Inverse inverse) {
            solve<method, guess, projection>(system, rhs, solution, work, budget, report, nullptr, stream, inverse);
        }

        template <KrylovMethod method, InitialGuess guess, MultigridProjection projection, typename System, detail::KrylovVector<Domain, axes, site, false> Rhs, typename Field, typename Inverse>
            requires detail::KrylovSystem<System, Domain, axes, method, Field, Inverse, site>
        static void solve_until(const System& system, Rhs rhs, Field& solution, WorkspaceFor<method, System> work, Tolerance<T> budget, Report& host, cuda::stream_ref stream, Inverse inverse) {
            solve<method, guess, projection>(system, rhs, solution, work, budget, nullptr, &host, stream, inverse);
        }

        template <KrylovMethod method, InitialGuess guess, MultigridProjection projection, typename System, detail::KrylovVector<Domain, axes, site, false> Rhs, typename Field, typename Inverse>
            requires detail::KrylovSystem<System, Domain, axes, method, Field, Inverse, site>
        [[nodiscard]] static Report solve_until(const System& system, Rhs rhs, Field& solution, WorkspaceFor<method, System> work, Tolerance<T> budget, cuda::stream_ref stream, Inverse inverse) {
            auto host = cuda::make_pinned_buffer<Report>(stream, 1, cuda::no_init);
            solve_until<method, guess, projection>(system, rhs, solution, work, budget, *host.data(), stream, inverse);
            return *host.data();
        }

        using Vector                     = Field<Domain, FP32, site, Storage::Linear, axes, NoGhost>;
        static constexpr unsigned count  = ControlVolume<Vector>::count;
        static constexpr unsigned blocks = (count + threads - 1) / threads;
        using Reduce                     = TransformReduce<count, threads, block_limit>;

        struct alignas(16) State {
            Report report;
            T rho, alpha, beta, squared;
            T residual_mean, z_mean, direction_mean, solution_mean;
            T threshold;
            bool use_tolerance;
            bool needs_preconditioner;

            __device__ bool active() const { return report.status == SolveStatus::Running && rho > T(0); }

            __device__ void prepare(T norm_squared, T mean) {
                squared       = norm_squared;
                residual_mean = mean;
                if (!cuda::std::isfinite(squared) || !cuda::std::isfinite(mean)) report.status = SolveStatus::Breakdown;
                needs_preconditioner = report.status == SolveStatus::Running && squared > T(0);
                if (!needs_preconditioner) rho = T(0);
            }

            __device__ void update(T next, T norm_squared, bool reset) {
                squared = norm_squared;
                beta    = reset ? T(0) : next / rho;
                rho     = next;
                if (!cuda::std::isfinite(squared) || !cuda::std::isfinite(rho) || !cuda::std::isfinite(static_cast<float>(beta)) || rho < T(0) || (rho == T(0) && squared != T(0))) report.status = SolveStatus::Breakdown;
            }

            template <bool multigrid>
            __device__ void assess(bool projected, bool last) {
                report.recursive_rms = cuda::std::sqrt(squared / T(count));
                if (report.status == SolveStatus::Breakdown) return;
                if (!cuda::std::isfinite(report.true_rms) || !cuda::std::isfinite(report.rhs_rms)) report.status = SolveStatus::Breakdown;
                else if (projected && use_tolerance && cuda::std::abs(report.rhs_mean) > threshold) report.status = SolveStatus::IncompatibleRhs;
                else if (report.true_rms <= threshold) report.status = SolveStatus::Converged;
                else if ((multigrid ? squared : rho) == T(0)) report.status = projected && !use_tolerance && report.rhs_mean != T(0) ? SolveStatus::IncompatibleRhs : SolveStatus::Breakdown;
                else if (last) report.status = use_tolerance ? SolveStatus::IterationLimit : SolveStatus::BudgetReached;
                else report.status = SolveStatus::Running;
                if constexpr (multigrid) needs_preconditioner = report.status == SolveStatus::Running;
            }
        };

        struct Statistics {
            T rhs{}, rhs_squared{}, residual{}, squared{}, peak{}, rho{};

            __device__ void operator+=(const Statistics& other) {
                rhs += other.rhs;
                rhs_squared += other.rhs_squared;
                residual += other.residual;
                squared += other.squared;
                peak = cuda::std::fmax(peak, other.peak);
                rho += other.rho;
            }
        };

        struct Products {
            T rho{}, squared{};

            __device__ void operator+=(const Products& other) {
                rho += other.rho;
                squared += other.squared;
            }
        };

        struct ProjectedProducts : Products {
            T residual{}, z{}, direction{};

            __device__ void operator+=(const ProjectedProducts& other) {
                Products::operator+=(other);
                residual += other.residual;
                z += other.z;
                direction += other.direction;
            }
        };

        struct ResidualMoments {
            T sum{}, squared{};

            __device__ void operator+=(const ResidualMoments& other) {
                sum += other.sum;
                squared += other.squared;
            }
        };

        template <KrylovMethod method, typename Op, typename Inverse>
        struct Preconditioner {
            static constexpr bool identity  = method == KrylovMethod::CG;
            static constexpr bool multigrid = method == KrylovMethod::MGPCG;
            Op op;
            Inverse inverse;

            __device__ float apply(float r, int3 index) const
                requires (!multigrid)
            {
                if constexpr (identity) return r;
                else if constexpr (method == KrylovMethod::DiagonalPCG) return r / op.diagonal(index);
                else return r * inverse.load(index);
            }
        };

        template <InitialGuess guess, bool restart, bool projected, typename Precondition, typename Rhs, typename Read, typename Write>
        struct Initialize {
            using Partial = Statistics;
            Precondition precondition;
            Rhs rhs;
            Read x;
            Write dst;
            Workspace work;
            T absolute, relative;
            bool use_tolerance;

            __device__ void accumulate(Partial& sum, unsigned i) const {
                const int3 index = ControlVolume<Vector>::index(i);
                const float b    = rhs.load(index);
                float r          = b;
                if constexpr (guess == InitialGuess::Zero) dst.store(index, 0.f);
                else r -= precondition.op.apply(x, index);
                work.residual[i] = r;
                if constexpr (!restart) {
                    sum.rhs += T(b);
                    sum.rhs_squared += T(b) * T(b);
                    sum.peak = cuda::std::fmax(sum.peak, cuda::std::abs(T(r)));
                }
                if constexpr (!restart || !projected || Precondition::multigrid) sum.squared += T(r) * T(r);
                if constexpr (projected) {
                    sum.residual += T(r);
                } else if constexpr (!Precondition::multigrid) {
                    const float z     = precondition.apply(r, index);
                    work.direction[i] = z;
                    sum.rho += T(r) * T(z);
                }
            }

            __device__ void finish(const Partial& sum, State& s) const {
                if constexpr (restart) {
                    ++s.report.restarts;
                } else {
                    s                         = {};
                    s.report.rhs_mean         = sum.rhs / T(count);
                    s.report.rhs_rms          = cuda::std::sqrt(sum.rhs_squared / T(count));
                    s.report.initial_rms      = cuda::std::sqrt(sum.squared / T(count));
                    s.report.true_rms         = s.report.initial_rms;
                    s.report.maximum_absolute = sum.peak;
                    s.use_tolerance           = use_tolerance;
                    s.threshold               = cuda::std::fmax(absolute, relative * s.report.rhs_rms);
                }
                if constexpr (Precondition::multigrid) {
                    s.prepare(sum.squared, sum.residual / T(count));
                    if constexpr (!restart) s.template assess<true>(projected, false);
                } else if constexpr (projected) {
                    s.residual_mean = sum.residual / T(count);
                } else {
                    if constexpr (!Precondition::identity) ++s.report.preconditioner_applications;
                    s.update(sum.rho, sum.squared, true);
                    if constexpr (!restart) s.template assess<false>(false, false);
                }
            }
        };

        template <typename Op>
        struct Product {
            using Partial = T;
            Op op;
            Workspace work;

            __device__ void accumulate(T& sum, unsigned i) const {
                const typename Vector::ReadView p{{work.direction}};
                const float q   = op.apply(p, ControlVolume<Vector>::index(i));
                work.product[i] = q;
                sum += T(work.direction[i]) * T(q);
            }

            __device__ void finish(T delta, State& s) const {
                if (!(delta > T(0)) || !cuda::std::isfinite(delta)) {
                    s.report.status = SolveStatus::Breakdown;
                    return;
                }
                s.alpha = s.rho / delta;
                if (!cuda::std::isfinite(static_cast<float>(s.alpha))) s.report.status = SolveStatus::Breakdown;
            }
        };

        template <bool projected, typename Write, typename Precondition>
        struct Update {
            using Partial = std::conditional_t<Precondition::multigrid, std::conditional_t<projected, ResidualMoments, T>, std::conditional_t<projected, T, Products>>;
            Write x;
            Workspace work;
            Precondition precondition;

            __device__ void accumulate(Partial& sum, unsigned i) const {
                const int3 index  = ControlVolume<Vector>::index(i);
                const float alpha = static_cast<float>(work.state->alpha);
                const float r     = fmaf(-alpha, work.product[i], work.residual[i]);
                x.store(index, fmaf(alpha, work.direction[i], x.load(index)));
                work.residual[i] = r;
                if constexpr (Precondition::multigrid && projected) {
                    sum.sum += T(r);
                    sum.squared += T(r) * T(r);
                } else if constexpr (Precondition::multigrid) {
                    sum += T(r) * T(r);
                } else if constexpr (projected) {
                    sum += T(r);
                } else {
                    const float z = precondition.apply(r, index);
                    if constexpr (!Precondition::identity) work.product[i] = z;
                    sum.rho += T(r) * T(z);
                    sum.squared += T(r) * T(r);
                }
            }

            __device__ void finish(const Partial& sum, State& s) const {
                ++s.report.iterations;
                if constexpr (Precondition::multigrid && projected) s.prepare(sum.squared, sum.sum / T(count));
                else if constexpr (Precondition::multigrid) s.prepare(sum, T(0));
                else if constexpr (projected) s.residual_mean = sum / T(count);
                else {
                    if constexpr (!Precondition::identity) ++s.report.preconditioner_applications;
                    s.update(sum.rho, sum.squared, false);
                }
            }
        };

        template <bool reset, bool projected, bool project_z, typename Precondition>
        struct PreconditionedProducts {
            using Partial = std::conditional_t<projected, ProjectedProducts, Products>;
            Workspace work;
            Precondition precondition;

            __device__ void accumulate(Partial& sum, unsigned i) const {
                float r = work.residual[i];
                if constexpr (projected) {
                    r                = static_cast<float>(T(r) - work.state->residual_mean);
                    work.residual[i] = r;
                    if constexpr (!reset) sum.direction += T(work.direction[i]);
                }
                float z;
                if constexpr (Precondition::multigrid) z = work.product[i];
                else {
                    z = precondition.apply(r, ControlVolume<Vector>::index(i));
                    if constexpr (!Precondition::identity) work.product[i] = z;
                }
                sum.rho += T(r) * T(z);
                sum.squared += T(r) * T(r);
                if constexpr (project_z) {
                    sum.residual += T(r);
                    sum.z += T(z);
                }
            }

            __device__ void finish(const Partial& sum, State& s) const {
                T rho = sum.rho;
                if constexpr (projected) {
                    s.residual_mean  = T(0);
                    s.direction_mean = sum.direction / T(count);
                    s.z_mean         = T(0);
                    if constexpr (project_z) {
                        s.z_mean = sum.z / T(count);
                        rho -= sum.residual * s.z_mean;
                    }
                }
                if constexpr (!Precondition::identity) ++s.report.preconditioner_applications;
                if constexpr (Precondition::multigrid) s.needs_preconditioner = false;
                s.update(rho, sum.squared, reset);
                if constexpr (reset && !Precondition::multigrid)
                    if (s.report.iterations == 0) s.template assess<false>(true, false);
            }
        };

        template <bool projected, bool multigrid, typename Op, typename Rhs, typename Read>
        struct Inspect {
            struct Partial {
                T squared{}, peak{}, recursive{};

                __device__ void operator+=(const Partial& other) {
                    squared += other.squared;
                    peak = cuda::std::fmax(peak, other.peak);
                    if constexpr (multigrid && projected) recursive += other.recursive;
                }
            };

            Op op;
            Rhs rhs;
            Read x;
            Report* output;
            bool last;
            const float* residual;
            const T* mean;

            __device__ void accumulate(Partial& sum, unsigned i) const {
                const T r = op.residual(x, rhs, ControlVolume<Vector>::index(i));
                sum.squared += r * r;
                sum.peak = cuda::std::fmax(sum.peak, cuda::std::abs(r));
                if constexpr (multigrid && projected) {
                    const T value = static_cast<float>(T(residual[i]) - *mean);
                    sum.recursive += value * value;
                }
            }

            __device__ void finish(const Partial& sum, State& s) const {
                s.report.true_rms         = cuda::std::sqrt(sum.squared / T(count));
                s.report.maximum_absolute = sum.peak;
                if constexpr (multigrid && projected) s.squared = sum.recursive;
                s.template assess<multigrid>(projected, last);
                *output = s.report;
            }
        };

    private:
        template <typename Write>
        static void normalize(Write dst, Workspace work, cuda::stream_ref stream) {
            if constexpr (site == Location::Cell) CellMean<Domain, T, threads, block_limit>::remove(dst, &work.state->solution_mean, work.scratch, stream, nullptr);
        }

        template <KrylovMethod method, InitialGuess guess, MultigridProjection projection, typename System, typename Rhs, typename Field, typename Budget, typename Inverse>
        static void solve(const System& system, Rhs rhs, Field& solution, WorkspaceFor<method, System> storage, Budget budget, Report* output, Report* host, cuda::stream_ref stream, Inverse inverse) {
            constexpr bool multigrid = method == KrylovMethod::MGPCG;
            const auto& op           = [&]() -> const auto& {
                if constexpr (multigrid) return system.op;
                else return system;
            }();
            const Workspace work = [&] {
                if constexpr (multigrid) return storage.krylov;
                else return storage;
            }();
            using Op                 = std::remove_cvref_t<decltype(op)>;
            using Precondition       = Preconditioner<method, Op, Inverse>;
            constexpr bool tolerance = std::same_as<Budget, Tolerance<T>>;
            const Precondition precondition{op, inverse};
            const auto x   = solution.read_view();
            const auto dst = solution.write_view();
            const auto z   = Precondition::identity ? work.residual : work.product;
            int limit;
            T absolute{}, relative{};
            if constexpr (tolerance) {
                output   = &work.state->report;
                limit    = budget.max_iterations;
                absolute = budget.absolute;
                relative = budget.relative;
            } else limit = budget.iterations;

            const auto readback = [&](std::size_t bytes) {
                const auto error = cudaMemcpyAsync(host, &work.state->report, bytes, cudaMemcpyDeviceToHost, stream.get());
                if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
                stream.sync();
            };

            const auto run = [&]<bool projected>() {
                const auto initialize = [&]<bool restart>() {
                    const Initialize<restart ? InitialGuess::Existing : guess, restart, projected, Precondition, Rhs, decltype(solution.read_view()), decltype(solution.write_view())> init{precondition, rhs, x, dst, work, absolute, relative, tolerance};
                    if constexpr (multigrid && restart) Reduce::template apply<false>(init, work.state, work.scratch, stream, &work.state->needs_preconditioner);
                    else Reduce::template apply<restart>(init, work.state, work.scratch, stream, nullptr);
                    if constexpr (projected && !multigrid) {
                        Reduce::template apply<restart>(PreconditionedProducts<true, true, true, Precondition>{work, precondition}, work.state, work.scratch, stream, nullptr);
                        detail::krylov_direction<count, true, true, true><<<blocks, threads, 0, stream.get()>>>(work.direction, z, work.state);
                    }
                };

                const auto inspect = [&](bool last) { Reduce::template apply<false>(Inspect<projected, multigrid, Op, Rhs, decltype(solution.read_view())>{op, rhs, x, output, last, work.residual, &work.state->residual_mean}, work.state, work.scratch, stream, nullptr); };
                const auto finish  = [&](bool last) {
                    if constexpr (projected) normalize(dst, work, stream);
                    inspect(last);
                };

                initialize.template operator()<false>();
                for (int i = 0; i < limit; ++i) {
                    if constexpr (tolerance) {
                        if (i % budget.check_interval == 0) {
                            if (i != 0) inspect(false);
                            readback(sizeof(SolveStatus));
                            if (host->status != SolveStatus::Running) {
                                if constexpr (projected) finish(false);
                                readback(sizeof(Report));
                                if (host->status != SolveStatus::Running) return;
                            }
                        }
                    }

                    const bool restart = i != 0 && budget.restart_interval && i % budget.restart_interval == 0;
                    if (restart) initialize.template operator()<true>();
                    if constexpr (multigrid) {
                        constexpr bool fused = projected && projection == MultigridProjection::Fused;
                        const typename Vector::ReadView residual{{work.residual}};
                        const typename Vector::WriteView correction{{work.product}};
                        const bool* enabled = &work.state->needs_preconditioner;
                        if constexpr (fused) {
                            const detail::ProjectedRhs<typename Vector::ReadView, T> input{residual, &work.state->residual_mean};
                            system.apply_preconditioner(input, correction, storage.multigrid, stream, enabled);
                        } else system.apply_preconditioner(residual, correction, storage.multigrid, stream, enabled);
                        const auto direction = [&]<bool reset>() {
                            Reduce::template apply<false>(PreconditionedProducts<reset, projected, fused, Precondition>{work, precondition}, work.state, work.scratch, stream, enabled);
                            detail::krylov_direction<count, projected, reset, false><<<blocks, threads, 0, stream.get()>>>(work.direction, z, work.state);
                        };
                        if (i == 0 || restart) direction.template operator()<true>();
                        else direction.template operator()<false>();
                    }

                    Reduce::template apply<true>(Product<Op>{op, work}, work.state, work.scratch, stream, nullptr);
                    Reduce::template apply<true>(Update<projected, decltype(solution.write_view()), Precondition>{dst, work, precondition}, work.state, work.scratch, stream, nullptr);
                    if constexpr (!multigrid) {
                        if constexpr (projected) Reduce::template apply<true>(PreconditionedProducts<false, true, true, Precondition>{work, precondition}, work.state, work.scratch, stream, nullptr);
                        if (i + 1 < limit && (!budget.restart_interval || (i + 1) % budget.restart_interval != 0)) {
                            detail::krylov_direction<count, projected, false, false><<<blocks, threads, 0, stream.get()>>>(work.direction, z, work.state);
                        }
                    }
                }
                finish(true);
                if constexpr (tolerance) readback(sizeof(Report));
            };

            if constexpr (Op::has_mass_term) run.template operator()<false>();
            else if constexpr (axes == PeriodicAxes::XYZ) run.template operator()<true>();
            else if (op.has_constant_nullspace) run.template operator()<true>();
            else run.template operator()<false>();
        }
    };

    template <typename Domain, PeriodicAxes axes, typename T, int threads, unsigned block_limit, Location site>
        requires (std::same_as<T, float> || std::same_as<T, double>)
    struct Krylov<Domain, axes, T, threads, block_limit, site>::Workspace {
        static constexpr std::size_t alignment     = alignof(State);
        static constexpr std::size_t stride        = (count * sizeof(float) + alignment - 1) / alignment * alignment;
        static constexpr std::size_t scratch_bytes = std::max(Reduce::template byte_count<Statistics>, Reduce::template byte_count<ProjectedProducts>);
        static constexpr std::size_t byte_count    = 3 * stride + sizeof(State) + scratch_bytes;

        float* residual;
        float* direction;
        float* product;
        State* state;
        std::byte* scratch;

        explicit Workspace(std::byte* storage)
            : residual(reinterpret_cast<float*>(storage)),
              direction(reinterpret_cast<float*>(storage + stride)),
              product(reinterpret_cast<float*>(storage + 2 * stride)),
              state(reinterpret_cast<State*>(storage + 3 * stride)),
              scratch(storage + 3 * stride + sizeof(State)) {}
    };
}
#endif
