#ifndef PYRO_SOLVER_STEP_PRESSURE_CUH
#define PYRO_SOLVER_STEP_PRESSURE_CUH
#include "execution.cuh"
#include "solver/fluid/projection.cuh"
#include "solver/numerics/types.cuh"
#include "state.cuh"
#include "types.cuh"
#include <optional>
#include <utility>

namespace pyro {
    template <typename Method>
    struct PressureStage {
        using Domain                                 = typename Method::Problem::Domain;
        using Potential                              = typename Projection<Domain>::Potential;
        using Workspace                              = typename Projection<Domain>::template Workspace<typename Method::Work>;
        static constexpr std::size_t workspace_bytes = Workspace::byte_count;

        const Projection<Domain> projection;
        Potential phi;
        std::optional<Potential> inverse;
        InitialGuess regular_guess{};

        PressureStage(const FlowConditions& conditions, StepExecution& execution)
            : projection(conditions),
              phi(execution.stream, execution.pool),
              execution(execution) {}

        void configure(Method method, InitialGuess guess) {
            if constexpr (Method::algorithm == LinearMethod::CachedDiagonalPCG) {
                auto& diagonal = inverse.emplace(execution.stream, execution.pool);
                method.matrix().inverse_diagonal(diagonal.write_view(), execution.stream);
                method.inverse = diagonal.read_view();
            }
            solver.emplace(std::move(method));
            regular_guess = guess;
        }

        template <typename State, typename Target>
        void initialize(State& state, bool project_initial, const BoundaryValues<float>& values, Target target, InitialGuess guess = InitialGuess::Zero) {
            const StageInput initial{{}, {}, 0, state.current, state.current, state.current, true};
            if (project_initial) project(state, initial, values, target, guess);
            else {
                if (regular_guess == InitialGuess::Existing) phi.fill(0.f, execution.stream);
                prepare_faces(state, initial, values, true);
            }
        }

        template <typename State>
        void preserve_increment(State& state, int slot, const BoundaryValues<float>& boundary) {
            if constexpr (!State::mac)
                if (state.face_prediction == FacePrediction::Incremental) projection.template reconstruct_faces<FaceReconstruction::Save>(state.velocity(slot).read_view(), state.faces(slot).write_view(), boundary, execution.stream, nullptr);
        }

        template <typename State>
        auto prepare_faces(State& state, const StageInput& stage, const BoundaryValues<float>& values, bool initial) {
            const auto slot   = stage.output_slot;
            const auto faces  = state.faces(slot).write_view();
            const auto stream = execution.stream;
            if constexpr (State::mac) projection.boundary.prepare_faces(faces, values, stream);
            else if (!initial && state.face_prediction == FacePrediction::Independent) projection.boundary.prepare_faces(faces, values, stream);
            else if (initial || state.face_prediction != FacePrediction::Incremental) projection.template reconstruct_faces<FaceReconstruction::Reconstruct>(state.velocity(slot).read_view(), faces, values, stream, nullptr);
            else if (stage.input_slot == slot) projection.template reconstruct_faces<FaceReconstruction::Restore>(state.velocity(slot).read_view(), faces, values, stream, nullptr);
            else {
                const auto history = FaceHistory{state.velocity(stage.base_slot).read_view(), state.velocity(stage.input_slot).read_view(), state.faces(stage.base_slot).read_view(), state.faces(stage.input_slot).read_view(), stage.scheme.blend};
                projection.template reconstruct_faces<FaceReconstruction::Increment>(state.velocity(slot).read_view(), faces, values, stream, history);
            }
            return faces;
        }

        template <typename State, typename Target>
        void project(State& state, const StageInput& stage, const BoundaryValues<float>& values, Target target, std::optional<InitialGuess> initial = std::nullopt) {
            const auto faces  = prepare_faces(state, stage, values, initial.has_value());
            const auto guess  = initial.value_or(regular_guess);
            const auto number = execution.submitted + !initial;
            const Workspace work(execution.scratch.data());
            const auto cells = [&] {
                if constexpr (State::mac) return nullptr;
                else return state.velocity(stage.output_slot).write_view();
            }();
            const detail::StepStatus status{execution.results.data(), execution.failures.data(), number, stage.index};
            projection.project_prepared(cells, faces, work.rhs, phi, *solver, work.solver, status, values, target, execution.stream, guess);
        }

    private:
        StepExecution& execution;
        std::optional<Method> solver;
    };
}
#endif
