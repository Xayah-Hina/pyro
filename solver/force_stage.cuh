#ifndef PYRO_SOLVER_FORCE_STAGE_CUH
#define PYRO_SOLVER_FORCE_STAGE_CUH
#include "config.cuh"
#include "solver/fluid/buoyancy.cuh"
#include "solver/fluid/confinement.cuh"
#include "solver/fluid/force.cuh"
#include "velocity_stage.cuh"
#include <concepts>
#include <functional>
#include <optional>
#include <vector>

namespace pyro {
    template <typename Velocity>
    struct ForceStage {
        std::optional<Confinement<VorticityStorage::Cached>> confinement;
        const Track<float>* strength{};
        std::size_t workspace_bytes{};

        void apply(Velocity& velocity, const StageInput& stage) {
            if (velocity.stage_viscosity()) velocity.accumulate_viscosity(stage);
            if (strength && confinement_phase == Phase::Stage) confinement->strength = strength->at(stage.time.at(stage.scheme.input));
            for (const auto& action : regular) action(velocity, stage, stage.dt());
        }

        void apply_final(Velocity& velocity, const StageInput& stage) {
            if (strength && confinement_phase == Phase::Final) confinement->strength = strength->at(stage.time.at(1.f));
            for (const auto& action : final) action(velocity, stage, stage.time.dt);
        }

        template <typename... Terms>
        void add(Phase phase, Terms&... terms) {
            reserve(terms...);
            (phase == Phase::Stage ? regular : final).emplace_back([&terms...](Velocity& velocity, const StageInput& stage, float dt) { apply_terms(velocity, stage, dt, terms...); });
        }

        template <BuoyancyMode mode, ForceDirection direction, typename... Slots>
        void add_buoyancy(const BuoyancyConfig& config, bool with_curl, const Slots&... fields) {
            auto* curl = with_curl ? &*confinement : nullptr;
            if (curl) reserve(*curl);
            Buoyancy<mode, direction> lift{config.heat_lift.at(0.), config.smoke_weight.at(0.)};
            if constexpr (direction == ForceDirection::Vector) {
                const auto up = config.up.at(0.);
                lift.up       = {up[0], up[1], up[2]};
            }
            const bool animated = !config.heat_lift.keys.empty() || !config.smoke_weight.keys.empty() || !config.up.keys.empty();
            (config.phase == Phase::Stage ? regular : final).emplace_back([lift, animated, &config, curl, &fields...](Velocity& velocity, const StageInput& stage, float dt) mutable {
                if (animated) {
                    const double t    = stage.time.at(config.phase == Phase::Stage ? stage.scheme.input : 1.f);
                    lift.heat_lift    = config.heat_lift.at(t);
                    lift.smoke_weight = config.smoke_weight.at(t);
                    if constexpr (direction == ForceDirection::Vector) {
                        const auto up = config.up.at(t);
                        lift.up       = {up[0], up[1], up[2]};
                    }
                }
                const auto force = lift.bind(fields...);
                if (curl) apply_terms(velocity, stage, dt, force, *curl);
                else apply_terms(velocity, stage, dt, force);
            });
        }

        void use_confinement(const ConfinementConfig& config) {
            confinement.emplace(config.strength.at(0.), config.epsilon, config.length);
            confinement_phase = config.phase;
            if (!config.strength.keys.empty()) strength = &config.strength;
        }

        template <VelocityMode mode, typename Term, typename Update>
        void add_drive(Phase phase, Term term, Update update) {
            (phase == Phase::Stage ? regular : final).emplace_back([term, phase, update](Velocity& velocity, const StageInput& stage, float dt) mutable {
                update(term, stage.time.at(phase == Phase::Stage ? stage.scheme.input : 1.f));
                if constexpr (mode == VelocityMode::Target)
                    if (phase == Phase::Stage) {
                        const auto apply = [&](auto& src, auto& dst) { Force::apply(dst.write_view(), dt, velocity.execution.stream, term.derivative(src.read_view())); };
                        apply(velocity.at(stage.input), velocity.at(stage.output));
                        if constexpr (!Velocity::mac)
                            if (velocity.prediction == Prediction::Independent) apply(velocity.faces(stage.input), velocity.faces(stage.output));
                        return;
                    }
                apply_terms(velocity, stage, dt, term);
            });
        }

    private:
        Phase confinement_phase{};
        std::vector<std::function<void(Velocity&, const StageInput&, float)>> regular, final;

        template <typename... Terms>
        void reserve(const Terms&... terms) {
            const auto bytes = []<typename Term>(const Term*) -> std::size_t {
                if constexpr (requires { Term::template byte_count<typename Velocity::Faces::ReadView>; }) return Term::template byte_count<typename Velocity::Faces::ReadView>;
                else return 0;
            };
            static_assert(((bytes(static_cast<Terms*>(nullptr)) != 0) + ... + 0) <= 1);
            ((workspace_bytes = std::max(workspace_bytes, bytes(&terms))), ...);
        }

        template <typename... Terms>
        static void apply_terms(Velocity& velocity, const StageInput& stage, float dt, const Terms&... terms) {
            const auto prepare = [&]<typename Term>(const Term& term) {
                if constexpr (requires { Term::template byte_count<typename Velocity::Faces::ReadView>; }) return term.prepare(velocity.faces(stage.input).read_view(), velocity.execution.scratch.data(), velocity.execution.stream);
                else if constexpr (std::invocable<const Term&, int, int>) return term(velocity.state.current, stage.input == detail::split_slot ? velocity.state.current : stage.input);
                else return term;
            };
            const auto apply = [&](const auto&... active) {
                Force::apply(velocity.at(stage.output).write_view(), dt, velocity.execution.stream, active...);
                if constexpr (!Velocity::mac)
                    if (velocity.prediction == Prediction::Independent) Force::apply(velocity.faces(stage.output).write_view(), dt, velocity.execution.stream, active...);
            };
            apply(prepare(terms)...);
        }
    };
}
#endif
