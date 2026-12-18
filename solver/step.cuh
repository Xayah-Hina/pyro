#ifndef PYRO_SOLVER_STEP_CUH
#define PYRO_SOLVER_STEP_CUH
#include "fluid/types.cuh"
#include "step/execution.cuh"
#include "step/fields.cuh"
#include "step/forces.cuh"
#include "step/pressure.cuh"
#include "step/state.cuh"
#include "step/types.cuh"
#include "step/velocity.cuh"
#include <algorithm>
#include <concepts>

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
        static constexpr bool mac        = State::mac;
        static constexpr bool multi      = method != Integration::Euler;
        static constexpr bool fixed      = Pressure::fixed;

        State& state;
        StepExecution execution;
        VelocityStage<State, method> velocity;
        ForceStage<State> forces;
        FieldStage<State, method> fields;
        Pressure pressure;

        Step(State& state, const FlowConditions& conditions, FacePrediction face_prediction, cuda::stream_ref stream, cuda::device_memory_pool& pool)
            : state(state),
              execution(stream, pool),
              velocity(state, conditions, execution),
              forces(state, execution),
              fields(state, conditions, execution),
              pressure(conditions, execution) {
            if constexpr (!mac) state.face_prediction = face_prediction;
        }

        Step(const Step&)            = delete;
        Step& operator=(const Step&) = delete;
        Step(Step&&)                 = delete;
        Step& operator=(Step&&)      = delete;

        std::size_t prepare() {
            const auto bytes = std::max({velocity.workspace_bytes, forces.workspace_bytes, pressure.workspace_bytes, fields.workspace_bytes});
            execution.prepare(bytes, std::max(velocity.report_bytes, fields.report_bytes), fixed);
            return bytes;
        }

        template <Submission submission, typename Boundary, typename Target>
            requires (fixed || submission == Submission::Checked)
        void advance(StepTime time, const Boundary& boundary, Target target) {
            constexpr int count = StageCoefficients::count(method);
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
                pressure.project(state, before, values(.5f), target);
            }
            fields.sample(time);
            fields.diffuse_before(time);

            int input = base;
            for (int i = 0; i < count; ++i) {
                const int output = (count - i) % 2 == 1 ? next : detail::intermediate_slot;
                const StageInput stage{time, StageCoefficients::at(method, i), i, base, input, output, i + 1 == count};

                velocity.predict(stage);
                if (velocity.stage_viscosity()) velocity.accumulate_viscosity(stage);
                forces.apply(stage);
                if (stage.last) forces.apply_final(stage);
                fields.advance_coupled(stage);

                if (stage.last && velocity.split == Splitting::Lie) velocity.diffuse_after(output, i, time);
                pressure.project(state, stage, values(stage.scheme.output_fraction), target);
                input = output;
            }

            if (strang) {
                const StageInput after{time, {}, count, base, next, next, true};
                pressure.preserve_increment(state, next, velocity.end_values);
                velocity.diffuse_after(next, count, time);
                pressure.project(state, after, velocity.end_values, target);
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
