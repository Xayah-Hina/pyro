#ifndef PYRO_SOLVER_NUMERICS_LINEAR_KRYLOV_CUH
#define PYRO_SOLVER_NUMERICS_LINEAR_KRYLOV_CUH
#include "mean.cuh"
#include "poisson.cuh"
#include "solver/grid/control_volume.cuh"
#include "solver/grid/types.cuh"
#include "solver/numerics/types.cuh"
#include <algorithm>
#include <cfloat>
#include <concepts>
#include <cstddef>
#include <cuda/cmath>
#include <cuda/launch>
#include <cuda/std/cmath>
#include <cuda/stream>
#include <type_traits>

namespace pyro {
    enum struct MultigridProjection : unsigned char { Fused, Separate };

    namespace detail {
        template <typename View, typename Domain, Location site, bool writable>
        concept KrylovVector = FieldView<View, writable> && OnGrid<View, Domain> && std::same_as<typename View::FieldType::Format, FP32> && (View::FieldType::location == site && View::FieldType::layout != Storage::Array);

        template <typename System, typename Domain, LinearMethod method, typename Field, typename Inverse, Location site>
        concept KrylovSystem = std::same_as<typename System::Domain, Domain> && (System::site == site) && requires(Field& solution) {
            { solution.read_view() } -> KrylovVector<Domain, site, false>;
            { solution.write_view() } -> KrylovVector<Domain, site, true>;
        } && ((method == LinearMethod::MGPCG && std::is_null_pointer_v<Inverse> && requires(System mg) {
            mg.op;
            typename System::Workspace;
        }) || (requires { System::has_mass_term; } && (((method == LinearMethod::CG || method == LinearMethod::DiagonalPCG) && std::is_null_pointer_v<Inverse>) || (method == LinearMethod::CachedDiagonalPCG && KrylovVector<Inverse, Domain, site, false>) )));

        template <unsigned count, bool projected, bool reset, typename State>
        __global__ void krylov_direction(float* direction, const float* z, const State* state) {
            const unsigned i = cuda::gpu_thread.index(cuda::grid).x;
            if (i >= count) return;
            if (!state->active()) return;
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

    template <typename Domain, typename T, int threads, unsigned block_limit, Location site>
        requires (std::same_as<T, float> || std::same_as<T, double>)
    struct Krylov {
        struct Workspace;

        template <typename MG>
        struct MultigridWorkspace {
            static constexpr std::size_t alignment  = std::max(Workspace::alignment, MG::Workspace::alignment);
            static constexpr std::size_t offset     = cuda::round_up(Workspace::byte_count, MG::Workspace::alignment);
            static constexpr std::size_t byte_count = offset + MG::Workspace::byte_count;

            Workspace krylov;
            typename MG::Workspace multigrid;

            explicit MultigridWorkspace(std::byte* storage)
                : krylov(storage),
                  multigrid(storage + offset) {}
        };

        template <LinearMethod method, typename System>
        using WorkspaceFor = std::conditional_t<method == LinearMethod::MGPCG, MultigridWorkspace<System>, Workspace>;

        using Vector                    = Field<Domain, FP32, site, Storage::Linear, NoGhost>;
        static constexpr unsigned count = ControlVolume<Vector>::count;
        static constexpr auto config    = cuda::distribute<threads>(count);
        using Reduce                    = TransformReduce<count, threads, block_limit>;

        struct alignas(16) State {
            SolveStatus* status;
            T rho, alpha, beta;
            T residual_mean, z_mean, direction_mean, solution_mean;
            bool needs_preconditioner, verify_zero, rhs_has_mean;

            __device__ bool active() const { return rho > T(0); }

            __device__ void breakdown() {
                *status              = SolveStatus::Breakdown;
                rho                  = T(0);
                needs_preconditioner = false;
                verify_zero          = false;
            }

            __device__ void prepare(T magnitude, T mean) {
                residual_mean = mean;
                if (!cuda::std::isfinite(magnitude) || !cuda::std::isfinite(mean)) return breakdown();
                needs_preconditioner = magnitude > T(0);
                if (!needs_preconditioner) {
                    verify_zero = active() || mean != T(0);
                    rho         = T(0);
                }
            }

            __device__ void update(T next, T squared, bool reset) {
                beta = reset ? T(0) : next / rho;
                if (!cuda::std::isfinite(squared) || !cuda::std::isfinite(next) || !cuda::std::isfinite(static_cast<float>(beta)) || next < T(0) || (next == T(0) && squared != T(0))) return breakdown();
                verify_zero = next == T(0) && (!reset || residual_mean != T(0));
                rho         = next;
            }
        };

        struct Products {
            T rho{}, squared{};

            __device__ void operator+=(const Products& other) {
                rho += other.rho;
                squared += other.squared;
            }
        };

        // Removing the mean annihilates every constant residual, including nonzero ones.
        struct ProjectedResidual {
            T sum{};
            float low{FLT_MAX}, high{-FLT_MAX};

            __device__ void operator+=(const ProjectedResidual& other) {
                sum += other.sum;
                low  = fminf(low, other.low);
                high = fmaxf(high, other.high);
            }
        };

        struct InitialProducts {
            T rhs{};
            ProjectedResidual residual;

            __device__ void operator+=(const InitialProducts& other) {
                rhs += other.rhs;
                residual += other.residual;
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

        template <LinearMethod method, typename Op, typename Inverse>
        struct Preconditioner {
            static constexpr bool identity  = method == LinearMethod::CG;
            static constexpr bool multigrid = method == LinearMethod::MGPCG;
            Op op;
            Inverse inverse;

            __device__ float apply(float r, int3 index) const
                requires (!multigrid)
            {
                if constexpr (identity) return r;
                else if constexpr (method == LinearMethod::DiagonalPCG) return r / op.diagonal(index);
                else return r * inverse.load(index);
            }
        };

        template <InitialGuess guess, bool projected, typename Precondition, typename Rhs, typename Read, typename Write>
        struct Initialize {
            using Partial = std::conditional_t<projected, InitialProducts, Products>;
            Precondition precondition;
            Rhs rhs;
            Read x;
            Write dst;
            Workspace work;
            SolveStatus* status;

            __device__ void accumulate(Partial& sum, unsigned i) const {
                const int3 index = ControlVolume<Vector>::index(i);
                const float b    = rhs.load(index);
                float r          = b;
                if constexpr (guess == InitialGuess::Zero) dst.store(index, 0.f);
                else r -= precondition.op.apply(x, index);
                work.residual[i] = r;
                if constexpr (projected) {
                    sum.rhs += T(b);
                    sum.residual += ProjectedResidual{T(r), r, r};
                } else {
                    sum.squared += T(r) * T(r);
                    if constexpr (!Precondition::multigrid) {
                        const float z     = precondition.apply(r, index);
                        work.direction[i] = z;
                        sum.rho += T(r) * T(z);
                    }
                }
            }

            __device__ void finish(const Partial& sum, State& s) const {
                s        = {};
                s.status = status;
                *status  = SolveStatus::Success;
                if constexpr (projected) {
                    s.rhs_has_mean = sum.rhs != T(0);
                    if constexpr (Precondition::multigrid) s.prepare(T(sum.residual.high) - T(sum.residual.low), sum.residual.sum / T(count));
                    else s.residual_mean = sum.residual.sum / T(count);
                } else if constexpr (Precondition::multigrid) s.prepare(sum.squared, T(0));
                else s.update(sum.rho, sum.squared, true);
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
                if (!(delta > T(0)) || !cuda::std::isfinite(delta)) return s.breakdown();
                s.alpha = s.rho / delta;
                if (!cuda::std::isfinite(static_cast<float>(s.alpha))) s.breakdown();
            }
        };

        template <bool projected, typename Write, typename Precondition>
        struct Update {
            using Partial = std::conditional_t<Precondition::multigrid, std::conditional_t<projected, ProjectedResidual, T>, std::conditional_t<projected, T, Products>>;
            Write x;
            Workspace work;
            Precondition precondition;

            __device__ void accumulate(Partial& sum, unsigned i) const {
                const int3 index  = ControlVolume<Vector>::index(i);
                const float alpha = static_cast<float>(work.state->alpha);
                const float value = fmaf(alpha, work.direction[i], x.load(index));
                const float r     = cuda::std::isfinite(value) ? fmaf(-alpha, work.product[i], work.residual[i]) : value;
                x.store(index, value);
                work.residual[i] = r;
                if constexpr (Precondition::multigrid && projected) sum += ProjectedResidual{T(r), r, r};
                else if constexpr (Precondition::multigrid) sum += T(r) * T(r);
                else if constexpr (projected) sum += T(r);
                else {
                    const float z = precondition.apply(r, index);
                    if constexpr (!Precondition::identity) work.product[i] = z;
                    sum.rho += T(r) * T(z);
                    sum.squared += T(r) * T(r);
                }
            }

            __device__ void finish(const Partial& sum, State& s) const {
                if constexpr (Precondition::multigrid && projected) s.prepare(T(sum.high) - T(sum.low), sum.sum / T(count));
                else if constexpr (Precondition::multigrid) s.prepare(sum, T(0));
                else if constexpr (projected) s.residual_mean = sum / T(count);
                else s.update(sum.rho, sum.squared, false);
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
                    s.direction_mean = sum.direction / T(count);
                    s.z_mean         = T(0);
                    if constexpr (project_z) {
                        s.z_mean = sum.z / T(count);
                        rho -= sum.residual * s.z_mean;
                    }
                }
                if constexpr (Precondition::multigrid) s.needs_preconditioner = false;
                s.update(rho, sum.squared, reset);
                if constexpr (projected) s.residual_mean = T(0);
            }
        };

        // A vanishing recursive residual can hide an incompatible RHS or loss of precision.
        template <typename Op, typename Rhs, typename Read>
        struct VerifyZero {
            using Partial = unsigned;
            Op op;
            Rhs rhs;
            Read x;

            __device__ void accumulate(unsigned& mismatches, unsigned i) const { mismatches += op.residual(x, rhs, ControlVolume<Vector>::index(i)) != 0.f; }

            __device__ void finish(unsigned mismatches, State& s) const {
                if (mismatches) *s.status = s.rhs_has_mean ? SolveStatus::IncompatibleRhs : SolveStatus::Breakdown;
            }
        };

        template <LinearMethod method, InitialGuess guess, MultigridProjection... projection, typename System, detail::KrylovVector<Domain, site, false> Rhs, typename Field, typename Inverse>
            requires detail::KrylovSystem<System, Domain, method, Field, Inverse, site>
        static void solve(const System& system, Rhs rhs, Field& solution, WorkspaceFor<method, System> storage, int iterations, SolveStatus* status, cuda::stream_ref stream, Inverse inverse) {
            constexpr bool multigrid = method == LinearMethod::MGPCG;
            static_assert(sizeof...(projection) == (multigrid ? 1 : 0));
            const auto& op = [&]() -> const auto& {
                if constexpr (multigrid) return system.op;
                else return system;
            }();
            const Workspace work = [&] {
                if constexpr (multigrid) return storage.krylov;
                else return storage;
            }();
            using Op                 = std::remove_cvref_t<decltype(op)>;
            using Precondition       = Preconditioner<method, Op, Inverse>;
            const Precondition precondition{op, inverse};
            const auto x   = solution.read_view();
            const auto dst = solution.write_view();
            const auto z   = Precondition::identity ? work.residual : work.product;

            const auto run = [&]<bool projected>() {
                const Initialize<guess, projected, Precondition, Rhs, decltype(solution.read_view()), decltype(solution.write_view())> init{precondition, rhs, x, dst, work, status};
                Reduce::template apply<false>(init, work.state, work.scratch, stream, nullptr);
                if constexpr (projected && !multigrid) {
                    Reduce::template apply<false>(PreconditionedProducts<true, true, true, Precondition>{work, precondition}, work.state, work.scratch, stream, nullptr);
                    cuda::launch(stream, config, detail::krylov_direction<count, true, true, State>, work.direction, z, work.state);
                }
                for (int i = 0; i < iterations; ++i) {
                    if constexpr (multigrid) {
                        constexpr bool fused = projected && ((projection == MultigridProjection::Fused) && ...);
                        const typename Vector::ReadView residual{{work.residual}};
                        const typename Vector::WriteView correction{{work.product}};
                        const bool* enabled = &work.state->needs_preconditioner;
                        if constexpr (fused) {
                            const detail::ProjectedRhs<typename Vector::ReadView, T> input{residual, &work.state->residual_mean};
                            system.apply_preconditioner(input, correction, storage.multigrid, stream, enabled);
                        } else system.apply_preconditioner(residual, correction, storage.multigrid, stream, enabled);
                        const auto direction = [&]<bool reset>() {
                            Reduce::template apply<false>(PreconditionedProducts<reset, projected, fused, Precondition>{work, precondition}, work.state, work.scratch, stream, enabled);
                            cuda::launch(stream, config, detail::krylov_direction<count, projected, reset, State>, work.direction, z, work.state);
                        };
                        if (i == 0) direction.template operator()<true>();
                        else direction.template operator()<false>();
                    }

                    Reduce::template apply<true>(Product<Op>{op, work}, work.state, work.scratch, stream, nullptr);
                    Reduce::template apply<true>(Update<projected, decltype(solution.write_view()), Precondition>{dst, work, precondition}, work.state, work.scratch, stream, nullptr);
                    if constexpr (!multigrid) {
                        if constexpr (projected) Reduce::template apply<true>(PreconditionedProducts<false, true, true, Precondition>{work, precondition}, work.state, work.scratch, stream, nullptr);
                        if (i + 1 < iterations) cuda::launch(stream, config, detail::krylov_direction<count, projected, false, State>, work.direction, z, work.state);
                    }
                }
                if constexpr (projected) CellMean<Domain, T, threads, block_limit>::remove(dst, &work.state->solution_mean, work.scratch, stream, nullptr);
                Reduce::template apply<false>(VerifyZero<Op, Rhs, decltype(solution.read_view())>{op, rhs, x}, work.state, work.scratch, stream, &work.state->verify_zero);
            };

            if constexpr (Op::has_mass_term) run.template operator()<false>();
            else if (op.has_constant_nullspace) run.template operator()<true>();
            else run.template operator()<false>();
        }
    };

    template <typename Domain, typename T, int threads, unsigned block_limit, Location site>
        requires (std::same_as<T, float> || std::same_as<T, double>)
    struct Krylov<Domain, T, threads, block_limit, site>::Workspace {
        static constexpr std::size_t alignment     = alignof(State);
        static constexpr std::size_t stride        = cuda::round_up(count * sizeof(float), alignment);
        static constexpr std::size_t scratch_bytes = Reduce::template byte_count<ProjectedProducts>;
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
