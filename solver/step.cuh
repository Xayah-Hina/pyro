#ifndef PYRO_SOLVER_STEP_CUH
#define PYRO_SOLVER_STEP_CUH
#include "field_stage.cuh"
#include "force_stage.cuh"
#include "pressure_stage.cuh"
#include "velocity_stage.cuh"
#include <algorithm>
#include <concepts>
#include <optional>

namespace pyro {
    enum struct Submission { Async, Checked };

    template <typename State, Integration method, typename Pressure>
        requires std::same_as<typename State::Domain, typename Pressure::Domain>
    struct Step {
        using StateType                  = State;
        using Domain                     = typename State::Domain;
        using Faces                      = typename State::FaceVelocity;
        using Velocity                   = typename State::Velocity;
        using PressureType               = Pressure;
        static constexpr auto integrator = method;
        static constexpr bool mac        = Velocity::vector_layout == VectorLayout::MAC;
        static constexpr bool multi      = method != Integration::Euler;
        static constexpr bool fixed      = Pressure::fixed;

        State& state;
        StepExecution execution;
        VelocityStage<State, method> velocity;
        ForceStage<VelocityStage<State, method>> forces;
        FieldStage<VelocityStage<State, method>> fields;
        Pressure pressure;

        Step(State& state, const FlowConditions& conditions, Prediction prediction, cuda::stream_ref stream, cuda::device_memory_pool& pool)
            : state(state),
              execution(stream, pool),
              velocity(state, conditions, prediction, execution),
              fields(velocity, conditions),
              pressure(conditions, execution) {}

        Step(const Step&)            = delete;
        Step& operator=(const Step&) = delete;
        Step(Step&&)                 = delete;
        Step& operator=(Step&&)      = delete;

        std::size_t prepare() {
            const auto bytes = std::max({velocity.workspace_bytes, forces.workspace_bytes, pressure.workspace_bytes, fields.workspace_bytes});
            execution.prepare(bytes, std::max(velocity.report_bytes, fields.report_bytes), fixed);
            return bytes;
        }

        template <typename Target>
        void initialize_velocity(bool project_initial, const BoundaryValues<float>& values, Target target, InitialGuess guess = InitialGuess::Zero) {
            const StageInput initial{{}, {}, 0, state.current, state.current, state.current, true};
            if (project_initial) {
                execution.checked = true;
                pressure.project(velocity, initial, values, target, guess);
            } else {
                if (pressure.regular_guess == InitialGuess::Existing) pressure.phi.fill(0.f, execution.stream);
                pressure.prepare_faces(velocity, initial, values, true);
            }
        }

        template <Submission submission, typename Boundary, typename Target>
            requires (fixed || submission == Submission::Checked)
        void advance(StepTime time, const Boundary& boundary, Target target) {
            constexpr int count = Stage::count(method);
            const int current   = state.current;
            const int next      = 1 - current;
            const bool strang   = velocity.split == Splitting::Strang;
            const int base      = strang ? detail::split_slot : current;
            execution.checked   = submission == Submission::Checked;

            const auto values = [&](float fraction) {
                if constexpr (std::same_as<Boundary, BoundaryValues<float>>) return boundary;
                else return boundary(time.at(fraction));
            };
            if (velocity.split || velocity.stage_viscosity()) {
                velocity.start_values = values(0.f);
                velocity.end_values   = values(1.f);
            }
            if (strang) {
                const StageInput before{time, {}, -1, current, current, base, false};
                velocity.diffuse_before(time);
                pressure.project(velocity, before, values(.5f), target, std::nullopt);
            }
            fields.begin_step(time);

            int input = base;
            for (int i = 0; i < count; ++i) {
                const int output = (count - i) % 2 == 1 ? next : detail::intermediate_slot;
                const StageInput stage{time, Stage::at(method, i), i, base, input, output, i + 1 == count};

                velocity.predict(stage);
                forces.apply(velocity, stage);
                if (stage.last) forces.apply_final(velocity, stage);
                fields.advance_coupled(stage);

                if (stage.last && velocity.split == Splitting::Lie) velocity.diffuse_after(output, i, time);
                pressure.project(velocity, stage, values(stage.scheme.output), target, std::nullopt);
                input = output;
            }

            if (strang) {
                const StageInput after{time, {}, count, base, next, next, true};
                pressure.preserve_increment(velocity, next, velocity.end_values);
                velocity.diffuse_after(next, count, time);
                pressure.project(velocity, after, velocity.end_values, target, std::nullopt);
            }

            fields.transport(time);
            fields.diffuse_after(time);
            fields.update(next, time);
            state.current = next;
            ++execution.submitted;
        }
    };
}
#endif
