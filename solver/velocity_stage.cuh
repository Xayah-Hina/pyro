#ifndef PYRO_SOLVER_VELOCITY_STAGE_CUH
#define PYRO_SOLVER_VELOCITY_STAGE_CUH
#include "config.cuh"
#include "execution_status.cuh"
#include "solver/fluid/advection.cuh"
#include "solver/fluid/diffusion.cuh"
#include "solver/fluid/flux.cuh"
#include "solver/fluid/integration.cuh"
#include "solver/fluid/state.cuh"
#include <algorithm>
#include <optional>

namespace pyro {
    template <typename State, Integration method>
    struct VelocityStage {
        using Domain                     = typename State::Domain;
        using Velocity                   = typename State::Velocity;
        static constexpr auto integrator = method;
        using Faces                      = typename State::FaceVelocity;
        static constexpr bool mac        = Velocity::vector_layout == VectorLayout::MAC;

        State& state;
        const Prediction prediction;
        const FlowConditions conditions;
        const AdvectionBoundary<true> boundary;
        AdvectionValues<float3> exterior{};
        const DomainConfig* animated_exterior{};
        StepExecution& execution;
        std::size_t workspace_bytes{}, report_bytes{};
        std::optional<Splitting> split;
        float viscosity{};
        BoundaryValues<float> start_values{}, end_values{};

        VelocityStage(State& state, const FlowConditions& flow, Prediction prediction, StepExecution& execution)
            : state(state),
              prediction(prediction),
              conditions(flow),
              boundary(flow),
              execution(execution) {
            if constexpr (method != Integration::Euler) {
                intermediate_faces.emplace(execution.stream, execution.pool);
                if constexpr (!mac) intermediate_cells.emplace(execution.stream, execution.pool);
            }
        }

        static auto sample(const DomainConfig& config, double t) {
            return BoundaryValues<float3>::generate([&](int i) {
                const auto v = config.boundaries[i].velocity.at(t);
                return float3{v[0], v[1], v[2]};
            });
        }

        Faces& faces(int slot) {
            if (slot == detail::split_slot) return *split_faces;
            if (slot == detail::intermediate_slot) return *intermediate_faces;
            return state.face[slot];
        }

        Velocity& at(int slot) {
            if constexpr (mac) return faces(slot);
            else {
                if (slot == detail::split_slot) return *split_cells;
                if (slot == detail::intermediate_slot) return *intermediate_cells;
                return state.cell[slot];
            }
        }

        void predict(const StageInput& stage) {
            if (animated_exterior) {
                if (momentum) exterior.current = sample(*animated_exterior, stage.time.at(stage.scheme.input));
                else if (stage.index == 0) exterior = {sample(*animated_exterior, stage.time.start), sample(*animated_exterior, stage.time.at(1.f))};
            }
            (this->*transport)(stage);
            if constexpr (!mac)
                if (prediction == Prediction::Independent) (this->*transport_faces)(stage);
        }

        template <typename Op, typename Trace, Filter filter, bool reuse>
        void use_advection() {
            static_assert(method == Integration::Euler || method == Integration::Midpoint);
            workspace_bytes = std::max(workspace_bytes, Op::template Workspace<Velocity, Velocity, reuse>::byte_count);
            transport       = &VelocityStage::advect<Op, Trace, filter, reuse, false>;
        }

        template <typename Op, typename Trace, Filter filter, bool reuse>
            requires (!mac)
        void use_face_advection() {
            static_assert(method == Integration::Euler || method == Integration::Midpoint);
            workspace_bytes = std::max(workspace_bytes, Op::template Workspace<Faces, Faces, reuse>::byte_count);
            transport_faces = &VelocityStage::advect<Op, Trace, filter, reuse, true>;
        }

        template <typename Op>
        void use_momentum() {
            momentum        = true;
            workspace_bytes = std::max(workspace_bytes, Op::template byte_count<Velocity>());
            transport       = &VelocityStage::momentum_step<Op, false>;
            if constexpr (!mac)
                if (prediction == Prediction::Independent) {
                    workspace_bytes = std::max(workspace_bytes, Op::template byte_count<Faces>());
                    transport_faces = &VelocityStage::momentum_step<Op, true>;
                }
        }

        template <typename Op>
        void use_viscosity(float coefficient, std::optional<Splitting> splitting, FixedBudget budget) {
            viscosity  = coefficient;
            iterations = budget;
            split      = splitting;
            if constexpr (!Op::implicit) {
                rate = &VelocityStage::viscosity_rate<Op>;
                if (!split) {
                    accumulate = &VelocityStage::add_viscosity<Op>;
                    return;
                }
            } else report_bytes = 3 * sizeof(typename Op::Report);
            workspace_bytes = std::max(workspace_bytes, Viscosity<Op>::template byte_count<Velocity>());
            if constexpr (!mac)
                if (prediction == Prediction::Independent) workspace_bytes = std::max(workspace_bytes, Viscosity<Op>::template byte_count<Faces>());
            if (split == Splitting::Strang) {
                split_faces.emplace(execution.stream, execution.pool);
                if constexpr (!mac) split_cells.emplace(execution.stream, execution.pool);
            }
            diffuse = &VelocityStage::apply_viscosity<Op>;
        }

        float explicit_rate() const { return rate ? (this->*rate)() : 0.f; }

        bool stage_viscosity() const { return accumulate != nullptr; }

        void accumulate_viscosity(const StageInput& stage) { (this->*accumulate)(stage); }

        void diffuse_before(StepTime time) { (this->*diffuse)(state.current, detail::split_slot, -1, .5f * time.dt, 0.f, .5f); }

        void diffuse_after(int slot, int index, StepTime time) {
            const bool half = split == Splitting::Strang;
            (this->*diffuse)(slot, slot, index, half ? .5f * time.dt : time.dt, half ? .5f : 0.f, 1.f);
        }

    private:
        void (VelocityStage::*accumulate)(const StageInput&){};
        void (VelocityStage::*diffuse)(int, int, int, float, float, float){};
        std::optional<Faces> intermediate_faces, split_faces;
        std::optional<Velocity> intermediate_cells, split_cells;
        bool momentum{};
        FixedBudget iterations{};
        void (VelocityStage::*transport)(const StageInput&){};
        void (VelocityStage::*transport_faces)(const StageInput&){};
        float (VelocityStage::*rate)() const {};

        template <bool face>
        auto& field(int slot) {
            if constexpr (face) return faces(slot);
            else return at(slot);
        }

        template <typename Op, typename Trace, Filter filter, bool reuse, bool face>
        void advect(const StageInput& stage) {
            const auto src     = field<face>(stage.base).read_view();
            const auto dst     = field<face>(stage.output).write_view();
            const auto carrier = faces(stage.input).read_view();
            const auto values  = method == Integration::Midpoint ? exterior.interval(0.f, stage.scheme.output) : exterior;
            if constexpr (Op::corrected) {
                using F = typename decltype(dst)::FieldType;
                typename Op::template Workspace<F, F, reuse> work(execution.scratch.data());
                Op::template apply<Trace, filter>(src, dst, carrier, boundary, values, work, stage.dt(), execution.stream);
            } else Op::template apply<Trace, filter>(src, dst, carrier, boundary, values, stage.dt(), execution.stream);
        }

        template <typename Op, bool face>
        void momentum_step(const StageInput& stage) {
            Op::apply(field<face>(stage.base).read_view(), field<face>(stage.input).read_view(), field<face>(stage.output).write_view(), faces(stage.input).read_view(), stage.scheme, stage.time.dt, execution.scratch.data(), execution.stream, exterior.current, boundary.walls);
        }

        template <typename Op>
        float viscosity_rate() const {
            const Viscosity<Op> op(viscosity, conditions, start_values, end_values);
            const auto limit = [&]<typename V>() {
                if constexpr (V::is_packed) return std::max({op.components[0].template explicit_rate<typename V::Packed>(), op.components[1].template explicit_rate<typename V::Packed>(), op.components[2].template explicit_rate<typename V::Packed>()});
                else return std::max({op.components[0].template explicit_rate<typename V::X>(), op.components[1].template explicit_rate<typename V::Y>(), op.components[2].template explicit_rate<typename V::Z>()});
            };
            const float primary = limit.template operator()<Velocity>();
            if constexpr (!mac)
                if (prediction == Prediction::Independent) return std::max(primary, limit.template operator()<Faces>());
            return primary;
        }

        template <typename Op>
        void add_viscosity(const StageInput& stage) {
            const Viscosity<Op> op(viscosity, conditions, start_values, end_values);
            op.accumulate(at(stage.input).read_view(), at(stage.output).write_view(), stage.dt(), stage.scheme.input, execution.stream);
            if constexpr (!mac)
                if (prediction == Prediction::Independent) op.accumulate(faces(stage.input).read_view(), faces(stage.output).write_view(), stage.dt(), stage.scheme.input, execution.stream);
        }

        template <typename Op>
        void apply_viscosity(int input, int output, int index, float dt, float from, float to) {
            const Viscosity<Op> op(viscosity, conditions, start_values, end_values);
            auto* report = reinterpret_cast<typename Op::Report*>(execution.diffusion.data());
            op.apply(at(input).read_view(), at(output).write_view(), dt, execution.scratch.data(), execution.stream, iterations, report, from, to);
            if constexpr (Op::implicit) execution.template record_diffusion<typename Op::Report>(StepOperation::Viscosity, index, 0);
            if constexpr (!mac)
                if (prediction == Prediction::Independent) {
                    op.apply(faces(input).read_view(), faces(output).write_view(), dt, execution.scratch.data(), execution.stream, iterations, report, from, to);
                    if constexpr (Op::implicit) execution.template record_diffusion<typename Op::Report>(StepOperation::FaceViscosity, index, 0);
                }
        }
    };
}
#endif
