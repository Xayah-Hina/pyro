#ifndef PYRO_SOLVER_STEP_CUH
#define PYRO_SOLVER_STEP_CUH
#include "fluid/flow_boundary.cuh"
#include "fluid/integration.cuh"
#include "fluid/types.cuh"
#include "grid/boundary.cuh"
#include "numerics/types.cuh"
#include "step/adaptive_step.cuh"
#include "step/execution.cuh"
#include "step/field_stage.cuh"
#include "step/force_stage.cuh"
#include "step/pressure_stage.cuh"
#include "step/state.cuh"
#include "step/velocity_stage.cuh"
#include <algorithm>
#include <concepts>
#include <cstddef>
#include <cuda/buffer>
#include <cuda/memory_pool>
#include <cuda/stream>
#include <optional>

namespace pyro {
    template <typename State, Integration integrator, typename Pressure>
    struct Step {
        static constexpr auto arrangement = State::arrangement;
        using Domain                      = typename State::Domain;

        State& state;
        StepExecution execution;
        VelocityStage<State, integrator> velocity;
        ForceStage<State> forces;
        FieldStage<State, integrator> fields;
        PressureStage<State, Pressure> pressure;

        template <typename... Coefficients>
        Step(State& state, const FlowConditions& conditions, Pressure settings, InitialGuess guess, cuda::stream_ref stream, cuda::device_memory_pool& pool, Coefficients... coefficient)
            : state(state),
              execution(stream, pool),
              velocity(state, conditions, execution),
              forces(state, execution),
              fields(state, conditions, execution),
              pressure(conditions, settings, guess, execution, coefficient...) {}

        Step(const Step&)            = delete;
        Step& operator=(const Step&) = delete;
        Step(Step&&)                 = delete;
        Step& operator=(Step&&)      = delete;

        std::size_t prepare() {
            const auto bytes  = std::max({velocity.workspace_bytes, forces.workspace_bytes, PressureStage<State, Pressure>::Workspace::byte_count, fields.workspace_bytes});
            execution.scratch = cuda::make_buffer<std::byte>(execution.stream, execution.pool.as_ref(), bytes, cuda::no_init);
            return bytes;
        }

        template <typename Target>
        void initialize(const BoundaryValues<float>& values, Target target, bool project_initial = true, InitialGuess guess = InitialGuess::Zero) {
            const StageInput initial{{}, {}, 0, state.current, state.current, state.current, true};
            velocity.prepare_projection(initial, values, true);
            if (project_initial) pressure.project(state, initial, values, target, guess);
            else if (pressure.regular_guess == InitialGuess::Existing) pressure.phi.fill(0.f, execution.stream);
        }

        float adaptive(StepLimits limits, double time, double remaining) {
            if (!controller) controller.emplace(execution.stream, execution.pool);
            return controller->adaptive(velocity, fields, limits, time, remaining);
        }

        template <typename Boundary, typename Target>
        void advance(StepTime time, const Boundary& boundary, Target target) {
            constexpr int count = StageCoefficients::count(integrator);
            const int current   = state.current;
            const int next      = 1 - current;
            const bool strang   = velocity.split == Splitting::Strang;
            const int base_slot = strang ? detail::split_slot : current;

            const auto values = [&](float fraction) {
                if constexpr (std::same_as<Boundary, BoundaryValues<float>>) return boundary;
                else return boundary(time.at(fraction));
            };
            if (velocity.split || velocity.stage_viscosity()) {
                velocity.start_values = values(0.f);
                velocity.end_values   = values(1.f);
            }
            if (strang) {
                const StageInput before{time, {}, -1, current, current, base_slot, false};
                velocity.diffuse_before(time);
                const auto half = values(.5f);
                velocity.prepare_projection(before, half);
                pressure.project(state, before, half, target);
            }
            fields.sample(time);
            fields.diffuse_before(time);

            int input_slot = base_slot;
            for (int i = 0; i < count; ++i) {
                const int output_slot = (count - i) % 2 == 1 ? next : detail::intermediate_slot;
                const StageInput stage{time, StageCoefficients::at(integrator, i), i, base_slot, input_slot, output_slot, i + 1 == count};

                velocity.predict(stage);
                if (velocity.stage_viscosity()) velocity.accumulate_viscosity(stage);
                forces.apply(stage);
                if (stage.last) forces.apply_final(stage);
                fields.advance_coupled(stage);

                if (stage.last && velocity.split == Splitting::Lie) velocity.diffuse_after(output_slot, i, time);
                const auto output_values = values(stage.scheme.output_fraction);
                velocity.prepare_projection(stage, output_values);
                pressure.project(state, stage, output_values, target);
                input_slot = output_slot;
            }

            if (strang) {
                const StageInput after{time, {}, count, base_slot, next, next, true};
                velocity.diffuse_after(next, count, time);
                velocity.prepare_projection(after, velocity.end_values);
                pressure.project(state, after, velocity.end_values, target);
            }

            fields.transport(time);
            fields.diffuse_after(time);
            fields.update(next, time);
            state.current = next;
            ++execution.submitted;
        }

    private:
        std::optional<AdaptiveStep<State>> controller;
    };
}
#endif
