#ifndef PYRO_SOLVER_STEP_FORCES_CUH
#define PYRO_SOLVER_STEP_FORCES_CUH
#include "execution.cuh"
#include "solver/fluid/buoyancy.cuh"
#include "solver/fluid/confinement.cuh"
#include "solver/fluid/force.cuh"
#include "solver/fluid/types.cuh"
#include "state.cuh"
#include "types.cuh"
#include <algorithm>
#include <concepts>
#include <functional>
#include <type_traits>
#include <utility>
#include <vector>

namespace pyro {
    template <typename State>
    struct ForceStage {
        State& state;
        StepExecution& execution;
        std::size_t workspace_bytes{};

        ForceStage(State& state, StepExecution& execution)
            : state(state),
              execution(execution) {}

        void apply(const StageInput& stage) {
            for (const auto& action : regular) action(stage, stage.dt(), stage.time.at(stage.scheme.input_fraction));
        }

        void apply_final(const StageInput& stage) {
            for (const auto& action : final) action(stage, stage.time.dt, stage.time.at(1.f));
        }

        template <typename... Terms>
        void add(bool at_end, Terms... terms) {
            const auto bytes = []<typename Term>(const Term*) constexpr -> std::size_t {
                using Active = decltype(sample(std::declval<const Term&>(), 0, 0, 0.));
                if constexpr (requires { Active::template byte_count<typename State::FaceVelocity::ReadView>; }) return Active::template byte_count<typename State::FaceVelocity::ReadView>;
                else return 0;
            };
            static_assert(((bytes(static_cast<Terms*>(nullptr)) != 0) + ... + 0) <= 1);
            ((workspace_bytes = std::max(workspace_bytes, bytes(&terms))), ...);
            (at_end ? final : regular).emplace_back([this, terms...](const StageInput& stage, float dt, double t) { apply_terms(stage, dt, sample(terms, state.current, stage.input_slot, t)...); });
        }

        template <typename... Slots>
        static auto buoyancy(auto lift, const Slots&... fields) {
            return [lift, &fields...](int current, int input, double t) { return sample(lift, current, input, t).bind(detail::transport_input(fields, current, input)...); };
        }

        template <VelocityMode mode, typename Source>
        void add_drive(bool at_end, Source source) {
            if constexpr (mode == VelocityMode::Target)
                if (!at_end) {
                    regular.emplace_back([this, source](const StageInput& stage, float dt, double t) {
                        const auto term  = source(t);
                        const auto apply = [&](auto& src, auto& dst) { Force::apply(dst.write_view(), dt, execution.stream, term.derivative(src.read_view())); };
                        apply(state.velocity(stage.input_slot), state.velocity(stage.output_slot));
                        if constexpr (!State::mac)
                            if (state.face_prediction == FacePrediction::Independent) apply(state.faces(stage.input_slot), state.faces(stage.output_slot));
                    });
                    return;
                }
            add(at_end, source);
        }

    private:
        std::vector<std::function<void(const StageInput&, float, double)>> regular, final;

        template <typename Term>
        static auto sample(const Term& term, int current, int input, double t) {
            if constexpr (std::invocable<const Term&, int, int, double>) return term(current, input, t);
            else if constexpr (std::invocable<const Term&, double>) return term(t);
            else return term;
        }

        template <typename... Terms>
        void apply_terms(const StageInput& stage, float dt, const Terms&... terms) {
            const auto prepare = [&]<typename Term>(const Term& term) {
                if constexpr (requires { Term::template byte_count<typename State::FaceVelocity::ReadView>; }) return term.prepare(state.faces(stage.input_slot).read_view(), execution.scratch.data(), execution.stream);
                else return term;
            };
            const auto apply = [&](const auto&... active) {
                Force::apply(state.velocity(stage.output_slot).write_view(), dt, execution.stream, active...);
                if constexpr (!State::mac)
                    if (state.face_prediction == FacePrediction::Independent) Force::apply(state.faces(stage.output_slot).write_view(), dt, execution.stream, active...);
            };
            apply(prepare(terms)...);
        }
    };
}
#endif
