#ifndef PYRO_SOLVER_NUMERICS_LINEAR_KRYLOV_CUH
#define PYRO_SOLVER_NUMERICS_LINEAR_KRYLOV_CUH
#include "nullspace.cuh"
#include "solver/grid/control_volume.cuh"
#include "solver/grid/types.cuh"
#include "solver/numerics/types.cuh"
#include "system.cuh"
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
        template <typename System, typename Matrix, LinearMethod method, typename Field, typename Inverse>
        concept KrylovSystem = LinearSolution<Field, Matrix> && ((method == LinearMethod::MGPCG && std::is_null_pointer_v<Inverse> && requires(System mg) {
            requires std::same_as<decltype(mg.op), const Matrix>;
            typename System::Workspace;
        }) || (std::same_as<System, Matrix> && (((method == LinearMethod::CG || method == LinearMethod::DiagonalPCG) && std::is_null_pointer_v<Inverse>) || (method == LinearMethod::CachedDiagonalPCG && LinearVector<Inverse, typename Matrix::Domain, Matrix::site, false>) )));

        template <unsigned count, bool projected, bool reset, typename State>
        __global__ void krylov_direction(float* direction, const float* z, const State* state) {
            const unsigned i = cuda::gpu_thread.index(cuda::grid).x;
            if (i >= count) return;
            if (!state->active()) {
                if constexpr (reset) direction[i] = 0.f;
                return;
            }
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

    template <typename Matrix, typename T = double, int threads = 256, unsigned block_limit = 4096>
        requires (std::same_as<T, float> || std::same_as<T, double>)
    struct Krylov {
        using Domain                          = typename Matrix::Domain;
        using Modes                           = typename Matrix::template Nullspace<T, threads, block_limit>;
        static constexpr auto site            = Matrix::site;
        static constexpr bool mean_projection = [] {
            if constexpr (std::is_void_v<Modes>) return false;
            else return Modes::constant_only;
        }();
        static constexpr bool explicit_projection = !std::is_void_v<Modes> && !mean_projection;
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

        using Vector                    = typename Matrix::Vector;
        static constexpr unsigned count = ControlVolume<Vector>::count;
        static constexpr auto config    = cuda::distribute<threads>(count);
        using Reduce                    = TransformReduce<count, threads, block_limit>;

        struct alignas(16) State {
            SolveStatus* status;
            T rho, alpha, beta;
            T residual_mean, z_mean, direction_mean, solution_mean;
            bool enabled, verify_zero;

            __device__ bool active() const { return rho > T(0); }

            __device__ void breakdown() {
                if (*status == SolveStatus::Success) *status = SolveStatus::Breakdown;
                rho         = T(0);
                enabled     = false;
                verify_zero = false;
            }

            __device__ void prepare(T magnitude, T mean) {
                residual_mean = mean;
                if (!cuda::std::isfinite(magnitude) || !cuda::std::isfinite(mean)) return breakdown();
                enabled = magnitude > T(0);
                if (!enabled) {
                    verify_zero = active() || mean != T(0);
                    rho         = T(0);
                }
            }

            __device__ void update(T next, T squared, bool reset) {
                beta = reset ? T(0) : next / rho;
                if (!cuda::std::isfinite(squared) || !cuda::std::isfinite(next) || !cuda::std::isfinite(static_cast<float>(beta)) || next < T(0) || (next == T(0) && squared != T(0))) return breakdown();
                verify_zero = next == T(0) && (!reset || residual_mean != T(0));
                rho         = next;
                enabled     = next > T(0);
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
            T rhs{}, norm{};
            ProjectedResidual residual;

            __device__ void operator+=(const InitialProducts& other) {
                rhs += other.rhs;
                norm += other.norm;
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

        template <LinearMethod method, typename Inverse>
        struct Preconditioner {
            static constexpr bool identity  = method == LinearMethod::CG;
            static constexpr bool multigrid = method == LinearMethod::MGPCG;
            Matrix op;
            Inverse inverse;

            __device__ float apply(float r, int3 index) const
                requires (!multigrid)
            {
                if constexpr (identity) return r;
                else if constexpr (method == LinearMethod::DiagonalPCG) return r / op.diagonal(index);
                else return r * inverse.load(index);
            }
        };

        template <InitialGuess guess, bool projected, bool reproject, typename Precondition, typename Rhs, typename Read, typename Write>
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
                if constexpr (requires { precondition.op.prescribed(index); }) {
                    if (precondition.op.prescribed(index)) {
                        dst.store(index, b);
                        work.residual[i] = work.direction[i] = 0.f;
                        return;
                    }
                }
                float r = b;
                if constexpr (guess == InitialGuess::Zero) dst.store(index, 0.f);
                else r -= precondition.op.apply(x, index);
                work.residual[i] = r;
                if constexpr (projected) {
                    sum.rhs += T(b);
                    sum.norm += T(fabsf(b));
                    sum.residual += ProjectedResidual{T(r), r, r};
                } else if constexpr (!reproject || Precondition::multigrid) {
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
                    if (incompatible_mode(sum.rhs, sum.norm)) *status = SolveStatus::IncompatibleRhs;
                    if constexpr (Precondition::multigrid) s.prepare(T(sum.residual.high) - T(sum.residual.low), sum.residual.sum / T(count));
                    else s.residual_mean = sum.residual.sum / T(count);
                } else if constexpr (Precondition::multigrid) s.prepare(sum.squared, T(0));
                else if constexpr (!reproject) s.update(sum.rho, sum.squared, true);
            }
        };

        struct Product {
            using Partial = T;
            Matrix op;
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

        template <bool projected, bool reproject, typename Write, typename Precondition>
        struct Update {
            using Partial = std::conditional_t<projected, std::conditional_t<Precondition::multigrid, ProjectedResidual, T>, std::conditional_t<Precondition::multigrid || reproject, T, Products>>;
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
                else if constexpr (Precondition::multigrid || reproject) sum += T(r) * T(r);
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
                else if constexpr (Precondition::multigrid || reproject) s.prepare(sum, T(0));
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
                s.update(rho, sum.squared, reset);
                if constexpr (projected) s.residual_mean = T(0);
            }
        };

        // A vanishing recursive residual can hide an incompatible RHS or loss of precision.
        template <typename Rhs, typename Read>
        struct VerifyZero {
            using Partial = unsigned;
            Matrix op;
            Rhs rhs;
            Read x;

            __device__ void accumulate(unsigned& mismatches, unsigned i) const { mismatches += op.residual(x, rhs, ControlVolume<Vector>::index(i)) != 0.f; }

            __device__ void finish(unsigned mismatches, State& s) const {
                if (mismatches && *s.status == SolveStatus::Success) *s.status = SolveStatus::Breakdown;
            }
        };

        template <LinearMethod method, InitialGuess guess, MultigridProjection projection = MultigridProjection::Fused, typename System, detail::LinearVector<Domain, site, false> Rhs, typename Field, typename Inverse>
            requires detail::KrylovSystem<System, Matrix, method, Field, Inverse>
        static void solve(const System& system, Rhs rhs, Field& solution, WorkspaceFor<method, System> storage, int iterations, SolveStatus* status, cuda::stream_ref stream, Inverse inverse) {
            constexpr bool multigrid = method == LinearMethod::MGPCG;

            const auto& op = [&]() -> const auto& {
                if constexpr (multigrid) return system.op;
                else return system;
            }();
            const Workspace work = [&] {
                if constexpr (multigrid) return storage.krylov;
                else return storage;
            }();
            using Precondition = Preconditioner<method, Inverse>;
            const Precondition precondition{op, inverse};
            const auto x   = solution.read_view();
            const auto dst = solution.write_view();
            const auto z   = Precondition::identity ? work.residual : work.product;

            const auto run = [&]<typename Nullspace>() {
                constexpr bool singular  = !std::is_void_v<Nullspace>;
                constexpr bool projected = singular && mean_projection;
                constexpr bool reproject = singular && explicit_projection;
                const Initialize<guess, projected, reproject, Precondition, Rhs, decltype(solution.read_view()), decltype(solution.write_view())> init{precondition, rhs, x, dst, work, status};
                Reduce::template apply<false>(init, work.state, work.scratch, stream, nullptr);
                if constexpr (reproject) {
                    const typename Vector::WriteView residual{{work.residual}};
                    Nullspace::project_residual(op, residual, work.scratch, stream, rhs, status);
                    if constexpr (!multigrid) {
                        Reduce::template apply<false>(PreconditionedProducts<true, false, false, Precondition>{work, precondition}, work.state, work.scratch, stream, nullptr);
                        cuda::launch(stream, config, detail::krylov_direction<count, false, true, State>, work.direction, z, work.state);
                    }
                }
                if constexpr (projected && !multigrid) {
                    Reduce::template apply<false>(PreconditionedProducts<true, true, true, Precondition>{work, precondition}, work.state, work.scratch, stream, nullptr);
                    cuda::launch(stream, config, detail::krylov_direction<count, true, true, State>, work.direction, z, work.state);
                }
                for (int i = 0; i < iterations; ++i) {
                    if constexpr (multigrid) {
                        constexpr bool fused = projected && projection == MultigridProjection::Fused;
                        const typename Vector::ReadView residual{{work.residual}};
                        const typename Vector::WriteView correction{{work.product}};
                        const bool* enabled = &work.state->enabled;
                        const auto input    = [&] {
                            if constexpr (fused) return detail::MeanFreeRhs<typename Vector::ReadView, T>{residual, &work.state->residual_mean};
                            else return residual;
                        }();
                        system.apply_preconditioner(input, correction, storage.multigrid, stream, enabled);
                        const auto direction = [&]<bool reset>() {
                            Reduce::template apply<false>(PreconditionedProducts<reset, projected, fused, Precondition>{work, precondition}, work.state, work.scratch, stream, enabled);
                            cuda::launch(stream, config, detail::krylov_direction<count, projected, reset, State>, work.direction, z, work.state);
                        };
                        if (i == 0) direction.template operator()<true>();
                        else direction.template operator()<false>();
                    }

                    if constexpr (reproject) Nullspace::project_solution(op, typename Vector::WriteView{{work.direction}}, work.scratch, stream, nullptr, nullptr, &work.state->enabled);
                    Reduce::template apply<true>(Product{op, work}, work.state, work.scratch, stream, nullptr);
                    Reduce::template apply<true>(Update<projected, reproject, decltype(solution.write_view()), Precondition>{dst, work, precondition}, work.state, work.scratch, stream, nullptr);
                    if constexpr (reproject) {
                        // Project the new residual before preconditioning and computing rho.
                        if (!multigrid || i + 1 < iterations) Nullspace::project_residual(op, typename Vector::WriteView{{work.residual}}, work.scratch, stream, nullptr, nullptr, &work.state->enabled);
                        if constexpr (!multigrid) Reduce::template apply<true>(PreconditionedProducts<false, false, false, Precondition>{work, precondition}, work.state, work.scratch, stream, nullptr);
                    }
                    if constexpr (!multigrid) {
                        if constexpr (projected) Reduce::template apply<true>(PreconditionedProducts<false, true, true, Precondition>{work, precondition}, work.state, work.scratch, stream, nullptr);
                        if (i + 1 < iterations) cuda::launch(stream, config, detail::krylov_direction<count, projected, false, State>, work.direction, z, work.state);
                    }
                }
                if constexpr (reproject) Nullspace::project_solution(op, dst, work.scratch, stream);
                else if constexpr (projected) Nullspace::project_solution(dst, &work.state->solution_mean, work.scratch, stream, nullptr);
                Reduce::template apply<false>(VerifyZero<Rhs, decltype(solution.read_view())>{op, rhs, x}, work.state, work.scratch, stream, &work.state->verify_zero);
            };

            if constexpr (!std::is_void_v<Modes>)
                if (op.singular()) return run.template operator()<Modes>();
            run.template operator()<void>();
        }
    };

    template <typename Matrix, typename T, int threads, unsigned block_limit>
        requires (std::same_as<T, float> || std::same_as<T, double>)
    struct Krylov<Matrix, T, threads, block_limit>::Workspace {
        static constexpr std::size_t alignment     = alignof(State);
        static constexpr std::size_t stride        = cuda::round_up(count * sizeof(float), alignment);
        static constexpr std::size_t scratch_bytes = [] {
            constexpr auto bytes = Reduce::template byte_count<ProjectedProducts>;
            if constexpr (explicit_projection) return std::max(bytes, Modes::scratch_bytes);
            else return bytes;
        }();
        static constexpr std::size_t byte_count = 3 * stride + sizeof(State) + scratch_bytes;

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
