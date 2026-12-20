#ifndef PYRO_SOLVER_STEP_PRESSURE_STAGE_CUH
#define PYRO_SOLVER_STEP_PRESSURE_STAGE_CUH
#include "execution.cuh"
#include "solver/fluid/flow_boundary.cuh"
#include "solver/fluid/projection.cuh"
#include "solver/grid/boundary.cuh"
#include "solver/numerics/linear/krylov.cuh"
#include "solver/numerics/linear/multigrid.cuh"
#include "solver/numerics/linear/relaxation.cuh"
#include "solver/numerics/types.cuh"
#include "state.cuh"
#include <cstddef>
#include <cuda/cmath>
#include <optional>
#include <type_traits>

namespace pyro {
    template <LinearMethod method, typename T = double, int levels = 0, typename Beta = void, IntergridMethod transfer = IntergridMethod::Trilinear, RelaxationMethod smoother = RelaxationMethod::WeightedJacobi, ColorMapping mapping = ColorMapping::CompactX, MultigridProjection fusion = MultigridProjection::Fused>
        requires ((method == LinearMethod::MGPCG || method == LinearMethod::Multigrid) ? levels >= 2 : levels == 0)
    struct PressureSolve {
        static constexpr auto algorithm  = method;
        static constexpr auto projection = fusion;
        using Real                       = T;
        using Coefficient                = Beta;

        int iterations;
        int sweeps       = 2;
        int coarse_steps = smoother == RelaxationMethod::WeightedJacobi ? 32 : 16;
        std::optional<float> omega{};

        template <typename Matrix>
        using System = typename decltype([] {
            if constexpr (levels > 0) return std::type_identity<Multigrid<Matrix, levels, T, transfer, smoother, mapping>>{};
            else return std::type_identity<Matrix>{};
        }())::type;

        template <typename Matrix, typename... Coefficients>
        auto assemble(const BoundaryConditions& conditions, Coefficients... coefficient) const {
            if constexpr (levels > 0) {
                using MG = System<Matrix>;
                typename MG::Smoothing smoothing{sweeps, coarse_steps};
                if (omega) smoothing.omega = *omega;
                return MG{conditions, smoothing, coefficient...};
            } else return Matrix{conditions, coefficient...};
        }
    };

    template <int levels, typename T = double>
    using MGPCG = PressureSolve<LinearMethod::MGPCG, T, levels>;

    template <typename State, typename Method>
    struct PressureStage {
        using Domain                    = typename State::Domain;
        using Projector                 = Projection<Domain, State::arrangement, typename Method::Coefficient>;
        using Matrix                    = typename Projector::Matrix;
        using Potential                 = typename Matrix::Vector;
        using Solver                    = Krylov<Matrix, typename Method::Real>;
        static constexpr auto algorithm = Method::algorithm;
        using System                    = typename Method::template System<Matrix>;
        using Work                      = typename decltype([] {
            if constexpr (algorithm == LinearMethod::Multigrid) return std::type_identity<typename System::Workspace>{};
            else return std::type_identity<typename Solver::template WorkspaceFor<algorithm, System>>{};
        }())::type;

        struct Workspace {
            static constexpr std::size_t alignment     = Work::alignment;
            static constexpr std::size_t solver_offset = cuda::round_up(Potential::Memory::byte_count, alignment);
            static constexpr std::size_t byte_count    = solver_offset + Work::byte_count;
            typename Potential::WriteView rhs;
            Work solver;
            explicit Workspace(std::byte* storage)
                : rhs{{reinterpret_cast<float*>(storage)}},
                  solver(storage + solver_offset) {}
        };

        const Projector projection;
        const System system;
        const int iterations;
        const InitialGuess regular_guess;
        Potential phi;
        std::optional<Potential> inverse;

        template <typename... Coefficients>
        PressureStage(const FlowConditions& conditions, Method settings, InitialGuess guess, StepExecution& execution, Coefficients... coefficient)
            : projection(conditions),
              system(settings.template assemble<Matrix>(Projector::pressure_conditions(conditions), coefficient...)),
              iterations(settings.iterations),
              regular_guess(guess),
              phi(execution.stream, execution.pool),
              execution(execution) {
            if constexpr (algorithm == LinearMethod::CachedDiagonalPCG) {
                auto& diagonal = inverse.emplace(execution.stream, execution.pool);
                system.inverse_diagonal(diagonal.write_view(), execution.stream);
            }
        }

        const Matrix& matrix() const {
            if constexpr (algorithm == LinearMethod::MGPCG || algorithm == LinearMethod::Multigrid) return system.op;
            else return system;
        }

        template <typename Target>
        void project(State& state, const StageInput& stage, const BoundaryValues<float>& values, Target target, std::optional<InitialGuess> initial = std::nullopt) {
            const Workspace work(execution.scratch.data());
            const detail::StepStatus status{execution.results.data(), execution.failures.data(), execution.submitted + !initial, stage.index};
            const auto solve = [&](auto rhs, auto& solution) {
                if (initial.value_or(regular_guess) == InitialGuess::Zero) solve_system<InitialGuess::Zero>(rhs, solution, work.solver, status.result);
                else solve_system<InitialGuess::Existing>(rhs, solution, work.solver, status.result);
            };
            const auto cells = [&] {
                if constexpr (State::has_auxiliary_faces) return state.velocity(stage.output_slot).write_view();
                else return nullptr;
            }();
            projection.project(matrix(), state.carrier(stage.output_slot).write_view(), cells, work.rhs, phi, solve, status, values, target, execution.stream);
        }

    private:
        StepExecution& execution;

        template <InitialGuess guess>
        void solve_system(typename Potential::ReadView rhs, Potential& solution, Work work, SolveStatus* status) const {
            if constexpr (algorithm == LinearMethod::Multigrid) system.template solve<guess>(rhs, solution, work, iterations, status, execution.stream);
            else if constexpr (algorithm == LinearMethod::CachedDiagonalPCG) Solver::template solve<algorithm, guess>(system, rhs, solution, work, iterations, status, execution.stream, inverse->read_view());
            else Solver::template solve<algorithm, guess, Method::projection>(system, rhs, solution, work, iterations, status, execution.stream, nullptr);
        }
    };
}
#endif
