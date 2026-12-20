#ifndef PYRO_SOLVER_STEP_VELOCITY_STAGE_CUH
#define PYRO_SOLVER_STEP_VELOCITY_STAGE_CUH
#include "execution.cuh"
#include "solver/fluid/advection.cuh"
#include "solver/fluid/diffusion.cuh"
#include "solver/fluid/face_prediction.cuh"
#include "solver/fluid/flow_boundary.cuh"
#include "solver/fluid/types.cuh"
#include "solver/grid/boundary.cuh"
#include "solver/grid/types.cuh"
#include "solver/numerics/sampling.cuh"
#include "state.cuh"
#include <algorithm>
#include <cstddef>
#include <functional>
#include <optional>

namespace pyro {
    template <typename State, Integration integrator>
    struct VelocityStage {
        using Velocity                            = typename State::Velocity;
        using Carrier                             = typename State::Carrier;
        static constexpr bool has_auxiliary_faces = State::has_auxiliary_faces;

        State& state;
        const FlowConditions conditions;
        const AdvectionBoundary<true> boundary;
        TransportValues<float3> exterior{};
        std::function<BoundaryValues<float3>(double)> sample_exterior;
        StepExecution& execution;
        std::size_t workspace_bytes{};
        std::optional<Splitting> split;
        bool momentum{};
        float viscosity{};
        BoundaryValues<float> start_values{}, end_values{};

        VelocityStage(State& state, const FlowConditions& flow, StepExecution& execution)
            : state(state),
              conditions(flow),
              boundary(flow),
              execution(execution) {
            if constexpr (integrator != Integration::Euler) {
                state.intermediate.emplace(execution.stream, execution.pool);
            }
        }

        void prepare_projection(const StageInput& stage, const BoundaryValues<float>& values, bool initial = false) {
            const auto slot = stage.output_slot;
            if constexpr (State::arrangement == GridArrangement::CellVertex) {
                state[slot].normal = boundary.velocity_values(values);
            } else {
                auto faces        = state.carrier(slot).write_view();
                const auto stream = execution.stream;
                if constexpr (!has_auxiliary_faces) boundary.prepare_faces(faces, values, stream);
                else if (!initial && state.advances_faces()) boundary.prepare_faces(faces, values, stream);
                else if (initial || state.face_prediction != FacePrediction::Incremental) reconstruct_faces<FaceReconstruction::Reconstruct>(state.velocity(slot).read_view(), faces, boundary, values, stream);
                else if (stage.input_slot == slot) reconstruct_faces<FaceReconstruction::Restore>(state.velocity(slot).read_view(), faces, boundary, values, stream);
                else {
                    const auto history = FaceHistory{state.velocity(stage.base_slot).read_view(), state.velocity(stage.input_slot).read_view(), state.carrier(stage.base_slot).read_view(), state.carrier(stage.input_slot).read_view(), stage.scheme.blend};
                    reconstruct_faces<FaceReconstruction::Increment>(state.velocity(slot).read_view(), faces, boundary, values, stream, history);
                }
            }
        }

        void predict(const StageInput& stage) {
            if (sample_exterior) {
                if (momentum) exterior.current = sample_exterior(stage.time.at(stage.scheme.input_fraction));
                else if (stage.index == 0) exterior = {sample_exterior(stage.time.start), sample_exterior(stage.time.at(1.f))};
            }
            (this->*transport)(stage);
            if constexpr (has_auxiliary_faces)
                if (state.advances_faces()) (this->*transport_faces)(stage);
        }

        template <typename Op, typename Trace, Filter velocity_filter = Filter::Trilinear>
        void use_advection() {
            static_assert(integrator == Integration::Euler || integrator == Integration::Midpoint);
            constexpr bool reuse = requires { typename Op::template Workspace<Velocity, Velocity, true>; };
            workspace_bytes      = std::max(workspace_bytes, Op::template Workspace<Velocity, Velocity, reuse>::byte_count);
            transport            = &VelocityStage::advect<Op, Trace, velocity_filter, reuse, false>;
        }

        template <typename Op, typename Trace, Filter velocity_filter = Filter::Trilinear>
            requires (has_auxiliary_faces)
        void use_face_advection() {
            static_assert(integrator == Integration::Euler || integrator == Integration::Midpoint);
            constexpr bool reuse = requires { typename Op::template Workspace<Carrier, Carrier, true>; };
            workspace_bytes      = std::max(workspace_bytes, Op::template Workspace<Carrier, Carrier, reuse>::byte_count);
            transport_faces      = &VelocityStage::advect<Op, Trace, velocity_filter, reuse, true>;
        }

        template <typename Op>
            requires (Carrier::vector_layout == VectorLayout::MAC)
        void use_momentum() {
            momentum        = true;
            workspace_bytes = std::max(workspace_bytes, Op::template Workspace<Velocity>::byte_count);
            transport       = &VelocityStage::momentum_step<Op, false>;
            if constexpr (has_auxiliary_faces)
                if (state.advances_faces()) {
                    workspace_bytes = std::max(workspace_bytes, Op::template Workspace<Carrier>::byte_count);
                    transport_faces = &VelocityStage::momentum_step<Op, true>;
                }
        }

        template <typename Op>
        void use_viscosity(float coefficient, std::optional<Splitting> splitting, int iterations) {
            viscosity        = coefficient;
            this->iterations = iterations;
            split            = splitting;
            if constexpr (!Op::implicit) {
                rate = &VelocityStage::viscosity_rate<Op>;
                if (!split) {
                    accumulate = &VelocityStage::add_viscosity<Op>;
                    return;
                }
            }
            workspace_bytes = std::max(workspace_bytes, Viscosity<Op>::template Workspace<Velocity>::byte_count);
            if constexpr (has_auxiliary_faces)
                if (state.advances_faces()) workspace_bytes = std::max(workspace_bytes, Viscosity<Op>::template Workspace<Carrier>::byte_count);
            if (split == Splitting::Strang) {
                state.split.emplace(execution.stream, execution.pool);
            }
            diffuse = &VelocityStage::apply_viscosity<Op>;
        }

        float explicit_rate() const { return rate ? (this->*rate)() : 0.f; }
        bool stage_viscosity() const { return accumulate != nullptr; }
        void accumulate_viscosity(const StageInput& stage) { (this->*accumulate)(stage); }
        void diffuse_before(StepTime time) { (this->*diffuse)(state.current, detail::split_slot, -1, .5f * time.dt, 0.f, .5f); }

        void diffuse_after(int slot, int stage_index, StepTime time) {
            const bool half = split == Splitting::Strang;
            if constexpr (has_auxiliary_faces)
                if (half && state.face_prediction == FacePrediction::Incremental) reconstruct_faces<FaceReconstruction::Save>(state.velocity(slot).read_view(), state.carrier(slot).write_view(), boundary, end_values, execution.stream);
            (this->*diffuse)(slot, slot, stage_index, half ? .5f * time.dt : time.dt, half ? .5f : 0.f, 1.f);
        }

    private:
        void (VelocityStage::*accumulate)(const StageInput&){};
        void (VelocityStage::*diffuse)(int, int, int, float, float, float){};

        int iterations{};
        void (VelocityStage::*transport)(const StageInput&){};
        void (VelocityStage::*transport_faces)(const StageInput&){};
        float (VelocityStage::*rate)() const {};

        template <bool face>
        auto& field(int slot) {
            if constexpr (face) return state.carrier(slot);
            else return state.velocity(slot);
        }

        template <typename Op, typename Trace, Filter velocity_filter, bool reuse, bool face>
        void advect(const StageInput& stage) {
            const auto src     = field<face>(stage.base_slot).read_view();
            const auto dst     = field<face>(stage.output_slot).write_view();
            const auto carrier = state.trace_velocity(stage.input_slot);
            auto values        = exterior;
            if constexpr (integrator == Integration::Midpoint) values.next = exterior.at(stage.scheme.output_fraction);
            if constexpr (Op::corrected) {
                using F = typename decltype(dst)::FieldType;
                typename Op::template Workspace<F, F, reuse> work(execution.scratch.data());
                Op::template apply<Trace, velocity_filter>(src, dst, carrier, boundary, values, work, stage.dt(), execution.stream);
            } else Op::template apply<Trace, velocity_filter>(src, dst, carrier, boundary, values, stage.dt(), execution.stream);
        }

        template <typename Op, bool face>
        void momentum_step(const StageInput& stage) {
            const auto values = sample_exterior ? exterior.current : exterior.at(stage.scheme.input_fraction);
            Op::apply(field<face>(stage.base_slot).read_view(), field<face>(stage.input_slot).read_view(), field<face>(stage.output_slot).write_view(), state.carrier(stage.input_slot).read_view(), stage.scheme, stage.time.dt, execution.scratch.data(), execution.stream, values, boundary.walls);
        }

        template <typename Op>
        float viscosity_rate() const {
            const Viscosity<Op> op(viscosity, conditions, start_values, end_values);
            const auto limit = [&]<typename V>() {
                if constexpr (V::is_packed) return std::max({op.components[0].template explicit_rate<typename V::Packed>(), op.components[1].template explicit_rate<typename V::Packed>(), op.components[2].template explicit_rate<typename V::Packed>()});
                else return std::max({op.components[0].template explicit_rate<typename V::X>(), op.components[1].template explicit_rate<typename V::Y>(), op.components[2].template explicit_rate<typename V::Z>()});
            };
            const float primary = limit.template operator()<Velocity>();
            if constexpr (has_auxiliary_faces)
                if (state.advances_faces()) return std::max(primary, limit.template operator()<Carrier>());
            return primary;
        }

        template <typename Op>
        void add_viscosity(const StageInput& stage) {
            const Viscosity<Op> op(viscosity, conditions, start_values, end_values);
            op.accumulate(state.velocity(stage.input_slot).read_view(), state.velocity(stage.output_slot).write_view(), stage.dt(), stage.scheme.input_fraction, execution.stream);
            if constexpr (has_auxiliary_faces)
                if (state.advances_faces()) op.accumulate(state.carrier(stage.input_slot).read_view(), state.carrier(stage.output_slot).write_view(), stage.dt(), stage.scheme.input_fraction, execution.stream);
        }

        template <typename Op>
        void apply_viscosity(int input_slot, int output_slot, int stage_index, float dt, float from, float to) {
            const Viscosity<Op> op(viscosity, conditions, start_values, end_values);
            auto* status = execution.results.data();
            op.apply(state.velocity(input_slot).read_view(), state.velocity(output_slot).write_view(), dt, execution.scratch.data(), execution.stream, iterations, status, from, to);
            if constexpr (Op::implicit) execution.record_diffusion(StepOperation::Viscosity, stage_index, 0);
            if constexpr (has_auxiliary_faces)
                if (state.advances_faces()) {
                    op.apply(state.carrier(input_slot).read_view(), state.carrier(output_slot).write_view(), dt, execution.scratch.data(), execution.stream, iterations, status, from, to);
                    if constexpr (Op::implicit) execution.record_diffusion(StepOperation::FaceViscosity, stage_index, 0);
                }
        }
    };
}
#endif
