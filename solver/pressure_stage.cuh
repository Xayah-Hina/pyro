#ifndef PYRO_SOLVER_PRESSURE_STAGE_CUH
#define PYRO_SOLVER_PRESSURE_STAGE_CUH
#include "execution_status.cuh"
#include "solver/fluid/integration.cuh"
#include "solver/fluid/projection.cuh"
#include "solver/fluid/state.cuh"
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

        template <typename Velocity>
        void preserve_increment(Velocity& velocity, int slot, const BoundaryValues<float>& boundary) {
            if constexpr (!Velocity::mac)
                if (velocity.prediction == Prediction::Incremental) projection.template reconstruct_faces<detail::Defect::Save>(velocity.at(slot).read_view(), velocity.faces(slot).write_view(), boundary, execution.stream, nullptr);
        }

        template <typename Velocity>
        auto prepare_faces(Velocity& velocity, const StageInput& stage, const BoundaryValues<float>& values, bool initial) {
            const auto slot   = stage.output;
            const auto faces  = velocity.faces(slot).write_view();
            const auto stream = execution.stream;
            if constexpr (Velocity::mac) projection.boundary.prepare_faces(faces, values, stream);
            else if (!initial && velocity.prediction == Prediction::Independent) projection.boundary.prepare_faces(faces, values, stream);
            else if (initial || velocity.prediction != Prediction::Incremental) projection.template reconstruct_faces<detail::Defect::Reconstruct>(velocity.at(slot).read_view(), faces, values, stream, nullptr);
            else if (stage.input == slot) projection.template reconstruct_faces<detail::Defect::Restore>(velocity.at(slot).read_view(), faces, values, stream, nullptr);
            else {
                const auto history = detail::FaceHistory{velocity.at(stage.base).read_view(), velocity.at(stage.input).read_view(), velocity.faces(stage.base).read_view(), velocity.faces(stage.input).read_view(), stage.scheme.blend};
                projection.template reconstruct_faces<detail::Defect::Increment>(velocity.at(slot).read_view(), faces, values, stream, history);
            }
            return faces;
        }

        template <typename Velocity, typename Target>
        void project(Velocity& velocity, const StageInput& stage, const BoundaryValues<float>& values, Target target, std::optional<InitialGuess> initial) {
            const auto faces  = prepare_faces(velocity, stage, values, initial.has_value());
            const auto guess  = initial.value_or(regular_guess);
            const auto number = execution.submitted + !initial;
            const auto stream = execution.stream;

            std::visit(
                [&](const auto& iteration) {
                    using Method   = std::remove_cvref_t<decltype(iteration)>;
                    using Report   = typename Method::Report;
                    const auto& op = iteration.matrix();
                    const typename Projection<Domain>::template Workspace<typename Method::Work> work(execution.scratch.data());
                    projection.build_rhs(op, faces, work.rhs, values, stream, target);

                    const typename Potential::ReadView rhs{{work.rhs.memory.data}};
                    auto* report = reinterpret_cast<Report*>(fixed ? reports.data() : pinned->data());
                    if (guess == InitialGuess::Zero) iteration.template solve<InitialGuess::Zero>(rhs, phi, work.solver, report, stream);
                    else iteration.template solve<InitialGuess::Existing>(rhs, phi, work.solver, report, stream);

                    const auto correct = [&](auto status) {
                        if constexpr (Velocity::mac) projection.correct_faces(op, faces, phi.read_view(), values, stream, status);
                        else projection.correct_cells(op, velocity.at(stage.output).write_view(), faces, phi.read_view(), values, stream, status);
                    };
                    if constexpr (fixed) {
                        correct(detail::StepStatus<Report>{report, execution.failures.data(), number, stage.index});
                        if (execution.checked) execution.check();
                    } else {
                        execution.failure.record(*report, StepOperation::Pressure, number, stage.index, 0, 0);
                        execution.failure.raise();
                        correct(nullptr);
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
