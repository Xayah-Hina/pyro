#ifndef PYRO_SOLVER_STEP_PRESSURE_CUH
#define PYRO_SOLVER_STEP_PRESSURE_CUH
#include "execution.cuh"
#include "solver/fluid/projection.cuh"
#include "solver/numerics/types.cuh"
#include "state.cuh"
#include "types.cuh"
#include <cuda/buffer>
#include <optional>
#include <tuple>
#include <type_traits>
#include <utility>
#include <variant>

namespace pyro {
    template <typename Matrix, typename First, typename... Methods>
        requires detail::ProjectionOperator<Matrix, typename Matrix::Domain>
    struct PressureStage {
        using Choices               = std::tuple<First, Methods...>;
        using Domain                = typename Matrix::Domain;
        using Operator              = std::remove_cv_t<Matrix>;
        using Potential             = typename Projection<Domain>::Potential;
        static constexpr bool fixed = First::fixed;
        static_assert(((Methods::fixed == fixed) && ...));

        const Projection<Domain> projection;
        Potential phi;
        std::optional<Potential> inverse;
        InitialGuess regular_guess{};
        std::size_t workspace_bytes{};

        PressureStage(const FlowConditions& conditions, StepExecution& execution)
            : projection(conditions),
              phi(execution.stream, execution.pool),
              execution(execution),
              reports(execution.stream, execution.pool.as_ref()) {}

        template <typename Method>
        void configure(Method method, InitialGuess guess) {
            using Report = typename Method::Report;
            if constexpr (Method::algorithm == LinearMethod::CachedDiagonalPCG) {
                auto& diagonal = inverse.emplace(execution.stream, execution.pool);
                method.matrix().inverse_diagonal(diagonal.write_view(), execution.stream);
                method.inverse = diagonal.read_view();
            }
            solver.emplace(std::in_place_type<Method>, std::move(method));
            regular_guess   = guess;
            workspace_bytes = Projection<Domain>::template Workspace<typename Method::Work>::byte_count;
            if constexpr (fixed) reports = cuda::make_buffer<std::byte>(execution.stream, execution.pool.as_ref(), sizeof(Report), cuda::no_init);
            else pinned.emplace(cuda::make_pinned_buffer<std::byte>(execution.stream, sizeof(Report), cuda::no_init));
        }

        template <typename State, typename Target>
        void initialize(State& state, bool project_initial, const BoundaryValues<float>& values, Target target, InitialGuess guess = InitialGuess::Zero) {
            const StageInput initial{{}, {}, 0, state.current, state.current, state.current, true};
            if (project_initial) {
                execution.checked = true;
                project(state, initial, values, target, guess);
            } else {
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
            const auto stream = execution.stream;

            std::visit(
                [&](const auto& iteration) {
                    using Method = std::remove_cvref_t<decltype(iteration)>;
                    using Report = typename Method::Report;
                    const typename Projection<Domain>::template Workspace<typename Method::Work> work(execution.scratch.data());
                    auto* report     = reinterpret_cast<Report*>(fixed ? reports.data() : pinned->data());
                    const auto cells = [&] {
                        if constexpr (State::mac) return nullptr;
                        else return state.velocity(stage.output_slot).write_view();
                    }();
                    const auto status = [&] {
                        if constexpr (fixed) return detail::StepStatus<Report>{report, execution.failures.data(), number, stage.index};
                        else return nullptr;
                    }();
                    projection.project_prepared(cells, faces, work.rhs, phi, iteration, work.solver, report, values, target, stream, guess, status);
                    if constexpr (fixed) {
                        if (execution.checked) execution.check();
                    } else {
                        execution.failure.record(*report, StepOperation::Pressure, number, stage.index, 0, 0);
                        execution.failure.raise();
                    }
                },
                *solver);
        }

    private:
        StepExecution& execution;
        std::optional<std::variant<First, Methods...>> solver;
        cuda::device_buffer<std::byte> reports;
        std::optional<decltype(cuda::make_pinned_buffer<std::byte>(std::declval<cuda::stream_ref>(), std::size_t{}, cuda::no_init))> pinned;
    };
}
#endif
