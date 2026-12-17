#ifndef PYRO_FLUID_STEP_CUH
#define PYRO_FLUID_STEP_CUH
#include "types.cuh"
#include "../core/timing.cuh"
#include "advection.cuh"
#include "dissipation.cuh"
#include "execution_status.cuh"
#include "flux.cuh"
#include "force.cuh"
#include "integration.cuh"
#include "projection.cuh"
#include "state.cuh"
#include "step_workspace.cuh"
#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cuda/buffer>
#include <cuda/memory_pool>
#include <cuda/std/array>
#include <cuda/stream>
#include <functional>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace pyro {
    enum struct StepPhase : unsigned char { Predict, Forces, FinalForces, Coupled, Viscosity, Faces, Rhs, Solve, Correct, Map, Field, DiffusePre, DiffusePost, Updates };

    template <typename Matrix, int transfer_order, StepControl control, typename ExpansionField>
        requires detail::ProjectionOperator<Matrix, typename Matrix::Domain, Matrix::periodic> && detail::ProjectionTransfer<transfer_order, Matrix::periodic> && detail::PoissonCell<typename ExpansionField::ReadView, typename Matrix::Domain, Matrix::periodic, false>
    struct PressureStage {
        using Domain                = typename Matrix::Domain;
        using Operator              = std::remove_cv_t<Matrix>;
        using Potential             = typename Projection<Domain, Matrix::periodic>::Potential;
        using Expansion             = typename ExpansionField::ReadView;
        static constexpr auto axes  = Matrix::periodic;
        static constexpr bool fixed = control == StepControl::Fixed;
        static constexpr int order  = transfer_order;

        const Projection<Domain, Matrix::periodic> projection;
        std::optional<Operator> op;
        Potential phi;
        BoundaryValues<float> values{};
        std::optional<Expansion> expansion;
        std::uint64_t count{};
        std::optional<PeriodicPoisson<Domain>> fft;
        cuda::buffer<std::byte, cuda::mr::device_accessible> reports;
        std::optional<decltype(cuda::make_pinned_buffer<std::byte>(std::declval<cuda::stream_ref>(), std::size_t{}, cuda::no_init))> pinned;
        InitialGuess guess = InitialGuess::Zero;
        typename Potential::WriteView rhs_view{};
        std::function<void()> setup;
        std::function<void(int, typename Potential::ReadView, InitialGuess, std::uint64_t, bool)> solve;

        PressureStage(const FlowConditions& conditions, cuda::stream_ref stream, cuda::device_memory_pool& pool)
            : projection(conditions),
              phi(stream, pool),
              reports(stream, pool.as_ref()) {}
    };

    template <typename State, typename Pressure, Integration integration>
        requires ((std::is_void_v<Pressure> && State::periodic == PeriodicAxes::XYZ && State::Velocity::vector_layout == VectorLayout::MAC && integration == Integration::Euler) || (!State::prescribed && std::same_as<typename State::Domain, typename Pressure::Domain> && State::periodic == Pressure::axes))
    struct Step {
        using StateType = State;
        static constexpr auto integrator = integration;
        using PressureType = Pressure;
        using Domain       = typename State::Domain;
        using Velocity     = typename State::Velocity;
        using Faces        = typename State::FaceVelocity;

        using Project = Projection<Domain, State::periodic>;
        using Read    = typename Project::Potential::ReadView;

        static constexpr auto axes       = State::periodic;
        static constexpr bool periodic   = axes == PeriodicAxes::XYZ;
        static constexpr bool mac        = Velocity::vector_layout == VectorLayout::MAC;
        static constexpr bool multi      = integration != Integration::Euler;
        static constexpr auto evolution  = State::prescribed ? VelocityEvolution::Prescribed : std::is_void_v<Pressure> ? VelocityEvolution::Advected : VelocityEvolution::Projected;
        static constexpr bool projected  = evolution == VelocityEvolution::Projected;
        static constexpr bool prescribed = evolution == VelocityEvolution::Prescribed;
        static constexpr bool fixed      = [] {
            if constexpr (projected) return Pressure::fixed;
            else return true;
        }();

        template <Location site>
        struct MapGroup {
            using Coordinate                 = Field<Domain, std::conditional_t<periodic, FP32, FP32x4>, site, Storage::Linear, axes, NoGhost>;
            static constexpr auto count      = Coordinate::active_box.size();
            static constexpr auto byte_count = (count * (periodic ? 3 : 4) * sizeof(float) + alignof(float4) - 1) / alignof(float4) * alignof(float4);
            std::size_t index;

            template <bool writable>
            static auto view(std::byte* storage) {
                using View = typename Coordinate::template View<writable>;
                if constexpr (periodic) {
                    auto* data = reinterpret_cast<float*>(storage);
                    return cuda::std::array<View, 3>{View{{data}}, View{{data + count}}, View{{data + 2 * count}}};
                } else return View{{reinterpret_cast<float4*>(storage)}};
            }
        };

        State& state;
        cuda::stream_ref stream;
        std::conditional_t<projected, Pressure, std::monostate> pressure;
        std::uint64_t submitted{};
        Timing<StepPhase>* timing{};
        std::function<void(Stage, BoundaryValues<float>&)> on_stage;
        bool incremental_faces = !mac && multi;
        std::function<BoundaryValues<float>(float)> boundary_at;

        Step(State& state, const FlowConditions& conditions, cuda::stream_ref stream, cuda::device_memory_pool& pool)
            : state(state),
              stream(stream),
              pressure([&] {
                  if constexpr (projected) return Pressure(conditions, stream, pool);
                  else return std::monostate{};
              }()),
              passive_boundary(conditions),
              velocity_boundary(conditions),
              workspace(stream, pool),
              pool(pool),
              diffusion_records(stream, pool.as_ref()),
              failures(stream, pool.as_ref()) {}

        Step(State& state, cuda::stream_ref stream, cuda::device_memory_pool& pool)
            requires periodic
            : Step(state, {}, stream, pool) {}

        Step(const Step&)            = delete;
        Step& operator=(const Step&) = delete;
        Step(Step&&)                 = delete;
        Step& operator=(Step&&)      = delete;

        template <typename Op, typename Trace, Filter filter, bool reuse_target, typename... Values>
            requires (!prescribed && sizeof...(Values) == (periodic ? 0 : 1))
        void bind_velocity(Values&... values) {
            static_assert(integration == Integration::Euler || integration == Integration::Midpoint);
            workspace.velocity = Op::template Workspace<Velocity, Velocity, reuse_target>::byte_count;
            predict            = [this, &values...](float dt) { transport<Op, Trace, filter, CarrierTime::Old, reuse_target, true>(velocity(base()).read_view(), velocity(output).write_view(), dt * stage.scale, values...); };
        }

        template <typename Op, typename Trace, Filter filter, bool reuse_target, typename... Values>
            requires (!mac && sizeof...(Values) == (periodic ? 0 : 1))
        void bind_face_prediction(Values&... values) {
            static_assert(integration == Integration::Euler || integration == Integration::Midpoint);
            independent_faces = true;
            workspace.faces   = Op::template Workspace<Faces, Faces, reuse_target>::byte_count;
            predict_faces     = [this, &values...](float dt) { transport<Op, Trace, filter, CarrierTime::Old, reuse_target, true>(faces(base()).read_view(), faces(output).write_view(), dt * stage.scale, values...); };
        }

        template <typename Op, bool independent>
        void bind_momentum(auto& exterior, Budget* momentum, Budget* face_momentum)
            requires projected
        {
            static_assert(Pressure::Operator::stencil == PoissonStencil::Second);
            workspace.velocity = Op::template byte_count<Velocity>(momentum != nullptr);
            predict            = [this, &exterior, momentum](float dt) { Op::apply(velocity(base()).read_view(), velocity(input).read_view(), velocity(output).write_view(), faces(input).read_view(), stage, dt, workspace.storage.data(), stream, exterior, velocity_boundary.walls, momentum ? momentum + 3 * stage_index : nullptr); };
            if constexpr (!mac && independent) {
                independent_faces = true;
                workspace.faces   = Op::template byte_count<Faces>(face_momentum != nullptr);
                predict_faces     = [this, &exterior, face_momentum](float dt) { Op::apply(faces(base()).read_view(), faces(input).read_view(), faces(output).write_view(), faces(input).read_view(), stage, dt, workspace.storage.data(), stream, exterior, velocity_boundary.walls, face_momentum ? face_momentum + 3 * stage_index : nullptr); };
            }
        }

        void bind_fft(const auto& matrix)
            requires (projected && periodic && fixed && Pressure::Operator::constant_coefficient)
        {
            pressure.op.emplace(matrix);
            pressure.fft.emplace(stream, pool);
            workspace.projection = pressure.fft->plan.byte_count;
            pressure.setup       = [this] {
                pressure.fft->plan.bind(workspace.storage.data());
                pressure.rhs_view = pressure.phi.write_view();
                const auto solver = Project::bind_fft(*pressure.op, *pressure.fft);
                pressure.solve    = [this, solver](int slot, Read rhs, InitialGuess, std::uint64_t, bool) {
                    timed(StepPhase::Solve, [&] { solver.launch(solver.op, rhs, pressure.phi, stream); }, 0);
                    timed(StepPhase::Correct, [&] { correct(slot, nullptr); }, 0);
                };
            };
        }

        template <KrylovMethod method, InitialGuess guess, typename Solver, MultigridProjection mode, typename System, typename Budget, typename Inverse>
            requires projected && (fixed == std::same_as<Budget, FixedBudget>)
        auto bind_krylov(System& system, Budget budget, Inverse inverse) {
            const auto& problem = [&]() -> const auto& {
                if constexpr (method == KrylovMethod::MGPCG) {
                    pressure.op.emplace(system.op);
                    return system;
                } else return pressure.op.emplace(system);
            }();
            return bind_iteration<guess, typename Solver::template WorkspaceFor<method, std::remove_cv_t<System>>, typename Solver::Report>([this, &problem, budget, inverse]<InitialGuess start>(auto work, auto* output) { return Project::template bind_krylov<method, start, Solver, mode>(problem, work, budget, stream, output, inverse); });
        }

        template <InitialGuess guess, typename MG, typename Budget>
            requires projected && (fixed == std::same_as<Budget, typename MG::FixedBudget>)
        auto bind_multigrid(MG& mg, Budget budget) {
            pressure.op.emplace(mg.op);
            return bind_iteration<guess, typename MG::Workspace, typename MG::Report>([this, &mg, budget]<InitialGuess start>(auto work, auto* output) { return Project::template bind_multigrid<start>(mg, work, budget, stream, output); });
        }

        template <typename FieldType>
        auto couple(FieldType (&fields)[2])
            requires projected
        {
            return FieldSlots<FieldType, true>{fields, multi, stream, pool};
        }

        template <typename FieldType>
        auto split_field(FieldType (&fields)[2]) {
            return FieldSlots<FieldType, false>{fields, false, stream, pool};
        }

        template <typename Op, typename Trace, Filter filter, CarrierTime time, bool reuse_target, typename Slots, typename... Args>
        unsigned add_field(Slots& fields, Args&&... args) {
            bind_views(
                fields,
                [this](auto views, auto values) {
                    using FieldType   = typename decltype(views(0).first)::FieldType;
                    workspace.passive = std::max(workspace.passive, Op::template Workspace<FieldType, FieldType, reuse_target>::byte_count);
                    fused.emplace_back(field_count, [this, views, values](float dt) {
                        const int n = state.current;
                        if constexpr (periodic) transport<Op, Trace, filter, time, reuse_target, false>(views(n).first, views(1 - n).second, dt);
                        else {
                            prepare_texture(views(n));
                            transport<Op, Trace, filter, time, reuse_target, false>(views(n).first, views(1 - n).second, dt, *values);
                        }
                    });
                },
                std::forward<Args>(args)...);
            return field_count++;
        }

        template <Location site, typename Trace, Filter filter, CarrierTime time>
            requires std::same_as<typename Trace::Domain, Domain>
        MapGroup<site> add_map_group() {
            auto& group     = groups.emplace_back();
            group.map_bytes = MapGroup<site>::byte_count;
            group.trace     = [this](float dt, bool forward) {
                with_carrier<time>([&](auto... frames) {
                    auto* base       = workspace.storage.data();
                    const auto trace = [&](const auto&... rules) {
                        Trace::template map<TraceDirection::Backward, filter>(frames..., MapGroup<site>::template view<true>(base), rules..., dt, stream);
                        if (forward) Trace::template map<TraceDirection::Forward, filter>(frames..., MapGroup<site>::template view<true>(base + MapGroup<site>::byte_count), rules..., dt, stream);
                    };
                    if constexpr (periodic) trace();
                    else trace(passive_boundary);
                });
            };
            return {groups.size() - 1};
        }

        template <typename Op, bool reuse_target, Location site, typename Slots, typename... Args>
        unsigned add_mapped(MapGroup<site> key, Slots& fields, Args&&... args) {
            auto& group = groups[key.index];
            bind_views<site>(
                fields,
                [this, &group](auto views, auto values) {
                    using FieldType = typename decltype(views(0).first)::FieldType;
                    static_assert(FieldType::ReadView::Lattice::location == site);
                    using Work = typename Op::template Workspace<FieldType, FieldType, reuse_target>;
                    group.forward |= Op::corrected;
                    group.work_bytes  = std::max(group.work_bytes, Work::byte_count);
                    group.offset      = group.map_bytes * (group.forward ? 2 : 1);
                    workspace.passive = std::max(workspace.passive, group.offset + group.work_bytes);
                    group.fields.emplace_back(field_count, [this, views, values](std::byte* scratch) {
                        const int n         = state.current;
                        auto* base          = workspace.storage.data();
                        const auto backward = MapGroup<site>::template view<false>(base);
                        const auto apply    = [&](const auto&... bc) {
                            if constexpr (Op::corrected) {
                                const auto forward = MapGroup<site>::template view<false>(base + MapGroup<site>::byte_count);
                                Work work(scratch);
                                Op::apply_mapped(views(n).first, views(1 - n).second, backward, forward, bc..., work, stream);
                            } else Op::apply_mapped(views(n).first, views(1 - n).second, backward, bc..., stream);
                        };
                        if constexpr (periodic) apply();
                        else {
                            prepare_texture(views(n));
                            apply(passive_boundary, *values);
                        }
                    });
                },
                std::forward<Args>(args)...);
            return field_count++;
        }

        template <typename Op, Integration method, CarrierTime time, typename Slots>
        unsigned add_flux(Slots& fields, auto& exterior, Budget* budgets) {
            static_assert(std::remove_reference_t<decltype(fields[0])>::location == Location::Cell);
            if constexpr (projected) static_assert(Pressure::Operator::accuracy == Op::divergence);
            static_assert(time != CarrierTime::Interpolated && !StageField<Slots>);
            workspace.passive = std::max(workspace.passive, Op::template byte_count<method, std::remove_reference_t<decltype(fields[0])>>(budgets != nullptr));
            fused.emplace_back(field_count, [this, &fields, &exterior, budgets](float dt) {
                const int n = state.current;
                const auto boundary = [&](float fraction) {
                    if constexpr (requires { exterior.interval(0.f, fraction); }) return FluxBoundary{exterior.interval(0.f, fraction).next, passive_boundary.walls};
                    else return FluxBoundary{exterior, passive_boundary.walls};
                };
                with_carrier<time>([&](auto frame) { Op::template advance<method>(detail::transport_input(fields, n, n), fields[1 - n].write_view(), frame, dt, workspace.storage.data(), stream, boundary, budgets); });
            });
            return field_count++;
        }

        template <typename Op, typename Slots, typename... Terms>
        void add_coupled(Slots& fields, auto& exterior, Budget* budgets, Terms&... terms)
            requires projected
        {
            static_assert(Pressure::Operator::accuracy == Op::divergence && std::remove_reference_t<decltype(fields[0])>::location == Location::Cell);
            static_assert(integration != Integration::Midpoint || Op::limiting == FluxLimit::None);
            static_assert(StageField<Slots>);
            workspace.coupled = std::max(workspace.coupled, Op::template Workspace<std::remove_reference_t<decltype(fields[0])>>::required_bytes(budgets != nullptr));
            coupled.emplace_back([this, &fields, &exterior, budgets, &terms...](float dt) {
                const auto src = detail::transport_input(fields, state.current, input == detail::split_slot ? state.current : input);
                const auto dst = fields[output].write_view();
                float decay    = 0.f;
                if constexpr (Op::limiting == FluxLimit::Positive && sizeof...(Terms)) {
                    const auto sink = [&]<typename T>(const T& term) {
                        if constexpr (std::same_as<T, Dissipation>) decay += term.rate;
                    };
                    (sink(terms), ...);
                }
                Op::apply(detail::transport_input(fields, state.current, state.current), src, dst, faces(input).read_view(), stage, dt, workspace.storage.data(), stream, {exterior, passive_boundary.walls}, budgets ? budgets + stage_index : nullptr, decay);
                if constexpr (sizeof...(Terms)) ControlVolume<std::remove_reference_t<decltype(fields[0])>>::template launch<ContinuousSource>(stream, src, dst, stage.scale * dt, stage.input, terms...);
            });
        }

        template <StageField Slots, typename Term>
        void add_stage_source(Slots& fields, Term& term)
            requires projected
        {
            coupled.emplace_back([this, &fields, &term](float dt) {
                const auto src = detail::transport_input(fields, state.current, input == detail::split_slot ? state.current : input);
                ControlVolume<std::remove_reference_t<decltype(fields[0])>>::template launch<ContinuousSource>(stream, src, fields[output].write_view(), stage.scale * dt, stage.input, term);
            });
        }

        template <typename... Terms>
            requires projected && (sizeof...(Terms) > 0)
        void add_force(Terms&... terms) {
            static_assert((detail::stage_force<Terms> && ...));
            bind_forces(forces, terms...);
        }

        template <typename... Terms>
            requires projected && (sizeof...(Terms) > 0)
        void add_final_force(Terms&... terms) {
            bind_forces(final_forces, terms...);
        }

        void add_relaxation(auto& drive)
            requires projected
        {
            forces.emplace_back([this, &drive](float dt) {
                const auto apply = [&](auto& src, auto& dst) { Force::apply(dst.write_view(), dt, stream, drive.derivative(src.read_view())); };
                apply(velocity(input), velocity(output));
                if constexpr (!mac)
                    if (independent_faces) apply(faces(input), faces(output));
            });
        }

        template <typename Slots, typename... Terms>
            requires (sizeof...(Terms) > 0)
        void add_update(Slots& fields, Terms&... terms) {
            static_assert(detail::OnGrid<decltype(fields[0].write_view()), Domain, axes>);
            const std::array views{fields[0].write_view(), fields[1].write_view()};
            updates.emplace_back([this, views, &terms...](float dt) { ScalarUpdate::apply(views[1 - state.current], dt, stream, terms...); });
        }

        template <typename Viscous>
        void bind_viscosity(Viscous& viscosity, Splitting splitting, FixedBudget budget)
            requires projected
        {
            split               = splitting;
            workspace.diffusion = std::max(workspace.diffusion, Viscous::template byte_count<Velocity>());
            if constexpr (!mac) workspace.face_viscosity = Viscous::template byte_count<Faces>();
            if constexpr (Viscous::implicit) diffusion_bytes = std::max(diffusion_bytes, 3 * sizeof(typename Viscous::Report));
            velocity_diffusion = [this, &viscosity, budget](float dt, bool checked) {
                auto* status     = reinterpret_cast<typename Viscous::Report*>(diffusion_records.data());
                const int src    = output == detail::split_slot ? state.current : output;
                const float from = split == Splitting::Strang && output != detail::split_slot ? .5f : 0.f;
                const float to   = output == detail::split_slot ? .5f : 1.f;
                viscosity.apply(velocity(src).read_view(), velocity(output).write_view(), dt, workspace.storage.data(), stream, budget, status, from, to);
                if constexpr (Viscous::implicit) capture_status(status, StepOperation::Viscosity, checked, 0);
                if constexpr (!mac)
                    if (independent_faces) {
                        viscosity.apply(faces(src).read_view(), faces(output).write_view(), dt, workspace.storage.data(), stream, budget, status, from, to);
                        if constexpr (Viscous::implicit) capture_status(status, StepOperation::FaceViscosity, checked, 0);
                    }
            };
            if (splitting == Splitting::Strang) {
                split_faces.emplace(stream, pool);
                if constexpr (!mac) split_cells.emplace(stream, pool);
            }
        }

        template <typename Viscous>
        void add_stage_viscosity(Viscous& viscosity)
            requires projected && (!Viscous::implicit)
        {
            forces.emplace_back([this, &viscosity](float dt) {
                viscosity.accumulate(velocity(input).read_view(), velocity(output).write_view(), dt, stage.input, stream);
                if constexpr (!mac)
                    if (independent_faces) viscosity.accumulate(faces(input).read_view(), faces(output).write_view(), dt, stage.input, stream);
            });
        }

        template <Splitting splitting, typename Slots, typename Op, typename Balance>
        void add_diffusion(Slots& fields, Op& op, FixedBudget budget, Balance exchange) {
            workspace.diffusion = std::max(workspace.diffusion, Op::template Workspace<std::remove_reference_t<decltype(fields[0])>>::required_bytes(!std::is_null_pointer_v<Balance>));
            if constexpr (Op::implicit) diffusion_bytes = std::max(diffusion_bytes, sizeof(typename Op::Report));
            const auto diffuse = [this, &op, budget, exchange, field = int(after_transport.size())](auto src, auto dst, float dt, bool checked, float from, float to) {
                auto* status = reinterpret_cast<typename Op::Report*>(diffusion_records.data());
                auto out     = exchange;
                if constexpr (!std::is_null_pointer_v<Balance>)
                    if (from != 0.f) ++out;
                op.apply(src, dst, dt, workspace.storage.data(), stream, budget, status, from, to, out);
                if constexpr (Op::implicit) capture_status(status, StepOperation::Diffusion, checked, field);
            };
            if constexpr (splitting == Splitting::Strang) {
                static_assert(ManagedField<Slots>);
                fields.half.emplace(stream, pool);
                before_transport.emplace_back([this, &fields, diffuse](float dt, bool checked) { diffuse(fields[state.current].read_view(), fields.half->write_view(), .5f * dt, checked, 0.f, .5f); });
            }
            after_transport.emplace_back([this, &fields, diffuse](float dt, bool checked) {
                auto& q = fields[1 - state.current];
                diffuse(q.read_view(), q.write_view(), splitting == Splitting::Strang ? .5f * dt : dt, checked, splitting == Splitting::Strang ? .5f : 0.f, 1.f);
            });
        }

        std::size_t prepare() {
            if constexpr (multi) {
                intermediate_faces.emplace(stream, pool);
                if constexpr (!mac) intermediate_cells.emplace(stream, pool);
            }
            const auto bytes = workspace.prepare(independent_faces, stream, pool);
            if (diffusion_bytes) diffusion_records = cuda::make_buffer<std::byte>(stream, pool.as_ref(), diffusion_bytes, cuda::no_init);
            bool track_failures = diffusion_bytes != 0;
            if constexpr (projected && fixed) track_failures |= !pressure.fft;
            if (track_failures) {
                failures         = cuda::make_buffer<ExecutionStatus>(stream, pool.as_ref(), 1, cuda::no_init);
                const auto error = cudaMemsetAsync(failures.data(), 0, sizeof(ExecutionStatus), stream.get());
                if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
            }
            if constexpr (projected) pressure.setup();
            return bytes;
        }

        void advance_async(float dt)
            requires (!projected)
        {
            advance(dt, {}, nullptr, nullptr, false);
        }

        void advance_checked(float dt)
            requires (!projected)
        {
            advance(dt, {}, nullptr, nullptr, true);
        }

        template <InitialGuess guess, typename Target>
            requires projected && (std::is_null_pointer_v<Target> || std::same_as<Target, typename Pressure::Expansion>)
        void project_initial(const BoundaryValues<float>& values, Target target) {
            project(state.current, values, target, nullptr, guess, true, true);
        }

        template <typename Target>
            requires projected && (fixed && (std::is_null_pointer_v<Target> || std::same_as<Target, typename Pressure::Expansion>) )
        void advance_async(float dt, const BoundaryValues<float>& values, Target target) {
            advance(dt, values, target, nullptr, false);
        }

        template <typename Target>
            requires projected && (std::is_null_pointer_v<Target> || std::same_as<Target, typename Pressure::Expansion>)
        void advance_checked(float dt, const BoundaryValues<float>& values, Target target) {
            advance(dt, values, target, nullptr, true);
        }

        template <typename Target>
            requires projected && (fixed && (std::is_null_pointer_v<Target> || std::same_as<Target, typename Pressure::Expansion>) )
        void advance_async_with_rhs(float dt, const BoundaryValues<float>& values, typename Project::Potential& rhs, Target target) {
            advance(dt, values, target, &rhs, false);
        }

        template <typename Target>
            requires projected && (std::is_null_pointer_v<Target> || std::same_as<Target, typename Pressure::Expansion>)
        void advance_checked_with_rhs(float dt, const BoundaryValues<float>& values, typename Project::Potential& rhs, Target target) {
            advance(dt, values, target, &rhs, true);
        }

        void copy_status_async(ExecutionStatus& result) const {
            failure.raise();
            if (!failures.size()) {
                result = failure;
                return;
            }
            const auto error = cudaMemcpyAsync(&result, failures.data(), sizeof(ExecutionStatus), cudaMemcpyDeviceToHost, stream.get());
            if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
        }

        void check() {
            copy_status_async(failure);
            stream.sync();
            failure.raise();
        }

    private:
        struct Group {
            std::function<void(float, bool)> trace;
            std::vector<std::pair<unsigned, std::function<void(std::byte*)>>> fields;
            std::size_t map_bytes{}, work_bytes{}, offset{};
            bool forward{};
        };

        const AdvectionBoundary<axes, false> passive_boundary;
        const AdvectionBoundary<axes, true> velocity_boundary;
        StepWorkspace workspace;
        cuda::device_memory_pool& pool;
        std::size_t diffusion_bytes{};
        cuda::buffer<std::byte, cuda::mr::device_accessible> diffusion_records;
        cuda::buffer<ExecutionStatus, cuda::mr::device_accessible> failures;
        ExecutionStatus failure{};
        std::function<void(float)> predict, predict_faces;
        std::vector<std::function<void(float)>> forces, final_forces, coupled, updates;
        std::vector<std::pair<unsigned, std::function<void(float)>>> fused;
        unsigned field_count{};
        std::optional<Faces> intermediate_faces, split_faces;
        std::optional<Velocity> intermediate_cells, split_cells;
        int input{}, output{};
        bool independent_faces{}, split_start{};
        std::function<void(float, bool)> velocity_diffusion;
        std::vector<std::function<void(float, bool)>> before_transport, after_transport;
        std::vector<Group> groups;
        int stage_index{};
        Stage stage{};
        Splitting split = Splitting::Lie;

        template <typename Target>
        void advance(float dt, const BoundaryValues<float>& values, Target target, typename Project::Potential* retained, bool checked) {
            const int next      = 1 - state.current;
            constexpr int count = Stage::count(integration);
            input               = state.current;
            stage_index         = -1;
            auto boundary       = values;
            split_start         = split == Splitting::Strang;
            if constexpr (projected) {
                if (split_start) {
                    output = detail::split_slot;
                    if (boundary_at) boundary = boundary_at(.5f);
                    timed(StepPhase::Viscosity, [&] { velocity_diffusion(.5f * dt, checked); }, 0);
                    project(detail::split_slot, boundary, target, nullptr, pressure.guess, false, checked);
                    input = detail::split_slot;
                }
            }
            for (const auto& diffuse : before_transport) timed(StepPhase::DiffusePre, [&] { diffuse(dt, checked); }, 0);

            if constexpr (!prescribed) {
                for (int i = 0; i < count; ++i) {
                    stage_index = i;
                    stage       = Stage::at(integration, i);
                    output      = (count - i) % 2 == 1 ? next : detail::intermediate_slot;
                    if constexpr (projected) {
                        boundary = boundary_at ? boundary_at(stage.output) : values;
                        if (on_stage) on_stage(stage, boundary);
                    }

                    timed(
                        StepPhase::Predict,
                        [&] {
                            predict(dt);
                            if constexpr (!mac)
                                if (independent_faces) predict_faces(dt);
                        },
                        0);
                    if constexpr (projected) {
                        if (!forces.empty())
                            timed(
                                StepPhase::Forces,
                                [&] {
                                    for (const auto& force : forces) force(stage.scale * dt);
                                },
                                0);
                        if (i + 1 == count && !final_forces.empty())
                            timed(
                                StepPhase::FinalForces,
                                [&] {
                                    for (const auto& force : final_forces) force(dt);
                                },
                                0);
                        if (!coupled.empty())
                            timed(
                                StepPhase::Coupled,
                                [&] {
                                    for (const auto& field : coupled) field(dt);
                                },
                                0);

                        if (velocity_diffusion && i + 1 == count && split == Splitting::Lie) timed(StepPhase::Viscosity, [&] { velocity_diffusion(dt, checked); }, 0);
                        project(output, boundary, target, i + 1 == count && !split_start ? retained : nullptr, pressure.guess, false, checked);
                    }
                    input = output;
                }
            }

            if constexpr (projected) {
                if (split_start) {
                    ++stage_index;
                    if constexpr (!mac)
                        if (incremental_faces && !independent_faces) pressure.projection.template reconstruct_faces<Pressure::order, detail::Defect::Save>(velocity(next).read_view(), faces(next).write_view(), boundary, stream, nullptr);
                    timed(StepPhase::Viscosity, [&] { velocity_diffusion(.5f * dt, checked); }, 0);
                    project(next, boundary, target, retained, pressure.guess, false, checked);
                }
            }

            stage_index = count;
            for (const auto& [index, field] : fused) timed(StepPhase::Field, [&] { field(dt); }, index);
            for (unsigned i = 0; i < groups.size(); ++i) {
                const auto& group = groups[i];
                if (group.fields.empty()) continue;
                timed(StepPhase::Map, [&] { group.trace(dt, group.forward); }, i);
                for (const auto& [index, field] : group.fields) timed(StepPhase::Field, [&] { field(workspace.storage.data() + group.offset); }, index);
            }

            for (const auto& diffuse : after_transport) timed(StepPhase::DiffusePost, [&] { diffuse(dt, checked); }, 0);
            if (!updates.empty())
                timed(
                    StepPhase::Updates,
                    [&] {
                        for (const auto& update : updates) update(dt);
                    },
                    0);

            state.current = next;
            ++submitted;
        }

        template <typename Target>
        void project(int slot, const BoundaryValues<float>& values, Target target, typename Project::Potential* retained, InitialGuess guess, bool initial, bool checked) {
            pressure.values = values;
            if constexpr (std::is_null_pointer_v<Target>) pressure.expansion.reset();
            else pressure.expansion = target;
            auto faces = this->faces(slot).write_view();
            timed(
                StepPhase::Faces,
                [&] {
                    if constexpr (mac) pressure.projection.prepare_faces(faces, values, stream);
                    else if (!initial && independent_faces) pressure.projection.prepare_faces(faces, values, stream);
                    else if (initial || !incremental_faces) pressure.projection.template reconstruct_faces<Pressure::order, detail::Defect::Reconstruct>(velocity(slot).read_view(), faces, values, stream, nullptr);
                    else if (input == slot) pressure.projection.template reconstruct_faces<Pressure::order, detail::Defect::Restore>(velocity(slot).read_view(), faces, values, stream, nullptr);
                    else {
                        const int start    = slot == detail::split_slot ? state.current : base();
                        const auto history = detail::FaceHistory{velocity(start).read_view(), velocity(input).read_view(), this->faces(start).read_view(), this->faces(input).read_view(), slot == detail::split_slot ? 0.f : stage.blend};
                        pressure.projection.template reconstruct_faces<Pressure::order, detail::Defect::Increment>(velocity(slot).read_view(), faces, values, stream, history);
                    }
                },
                0);
            const auto rhs = retained ? retained->write_view() : pressure.rhs_view;
            timed(StepPhase::Rhs, [&] { pressure.projection.build_rhs(*pressure.op, faces, rhs, values, stream, target); }, 0);
            ++pressure.count;
            pressure.solve(slot, Read{{rhs.memory.data}}, guess, submitted + !initial, checked);
        }

        template <typename Status>
        void correct(int slot, Status status) {
            auto faces = this->faces(slot).write_view();
            if constexpr (mac) pressure.projection.correct_faces(*pressure.op, faces, pressure.phi.read_view(), pressure.values, stream, status);
            else pressure.projection.template correct_cells<Pressure::order>(*pressure.op, velocity(slot).write_view(), faces, pressure.phi.read_view(), pressure.values, stream, status);
        }

        template <InitialGuess guess, typename Work, typename Report, typename Bind>
        auto bind_iteration(Bind bind) {
            workspace.projection = Project::template Workspace<Work>::byte_count;
            pressure.guess       = guess;
            Report* output;
            if constexpr (fixed) {
                pressure.reports = cuda::make_buffer<std::byte>(stream, pool.as_ref(), sizeof(Report), cuda::no_init);
                output           = reinterpret_cast<Report*>(pressure.reports.data());
            } else {
                pressure.pinned.emplace(cuda::make_pinned_buffer<std::byte>(stream, sizeof(Report), cuda::no_init));
                output = reinterpret_cast<Report*>(pressure.pinned->data());
            }
            pressure.setup = [this, bind, output] {
                const typename Project::template Workspace<Work> storage(workspace.storage.data());
                pressure.rhs_view   = storage.rhs;
                const auto& work    = storage.solver;
                const auto zero     = bind.template operator()<InitialGuess::Zero>(work, output);
                const auto existing = bind.template operator()<InitialGuess::Existing>(work, output);
                pressure.solve      = [this, output, zero, existing](int slot, Read rhs, InitialGuess start, std::uint64_t number, bool checked) {
                    timed(
                        StepPhase::Solve,
                        [&] {
                            if (start == InitialGuess::Zero) zero.launch(zero.op, rhs, pressure.phi, stream);
                            else existing.launch(existing.op, rhs, pressure.phi, stream);
                        },
                        0);
                    if constexpr (fixed) {
                        timed(StepPhase::Correct, [&] { correct(slot, detail::StepStatus<Report>{output, failures.data(), number, stage_index}); }, 0);
                        if (checked) check();
                    } else {
                        failure.record(*output, StepOperation::Pressure, number, stage_index, 0, 0);
                        failure.raise();
                        timed(StepPhase::Correct, [&] { correct(slot, nullptr); }, 0);
                    }
                };
            };
            return output;
        }

        template <typename Report>
        void capture_status(Report* reports, StepOperation op, bool checked, int field) {
            const int count = op == StepOperation::Diffusion ? 1 : 3;
            detail::record_diffusion<<<1, 1, 0, stream.get()>>>(failures.data(), reports, count, op, submitted + 1, stage_index, field);
            if (checked) check();
        }

        int base() const { return split_start ? detail::split_slot : state.current; }

        Faces& faces(int slot) {
            if (slot == detail::split_slot) return *split_faces;
            if constexpr (multi)
                if (slot == detail::intermediate_slot) return *intermediate_faces;
            return state.face[slot];
        }

        Velocity& velocity(int slot) {
            if constexpr (mac) return faces(slot);
            else {
                if (slot == detail::split_slot) return *split_cells;
                if constexpr (multi)
                    if (slot == detail::intermediate_slot) return *intermediate_cells;
                return state.cell[slot];
            }
        }

        template <typename... Terms>
        void bind_forces(std::vector<std::function<void(float)>>& actions, Terms&... terms) {
            constexpr auto bytes = []<typename Term>(const Term*) -> std::size_t {
                if constexpr (requires { Term::template byte_count<typename Faces::ReadView>; }) return Term::template byte_count<typename Faces::ReadView>;
                else return 0;
            };
            static_assert(((bytes(static_cast<Terms*>(nullptr)) != 0) + ... + 0) <= 1);
            workspace.force = std::max({workspace.force, bytes(&terms)...});
            actions.emplace_back([this, &terms...](float dt) {
                const int n             = input;
                const auto prepare_term = [this, n]<typename Term>(const Term& term) {
                    if constexpr (requires { Term::template byte_count<typename Faces::ReadView>; }) return term.prepare(faces(n).read_view(), workspace.storage.data(), stream);
                    else if constexpr (std::invocable<const Term&, int, int>) return term(state.current, n == detail::split_slot ? state.current : n);
                    else return term;
                };
                const auto apply = [&](const auto&... active) {
                    if constexpr (mac) Force::apply(faces(output).write_view(), dt, stream, active...);
                    else {
                        Force::apply(velocity(output).write_view(), dt, stream, active...);
                        if (independent_faces) Force::apply(faces(output).write_view(), dt, stream, active...);
                    }
                };
                apply(prepare_term(terms)...);
            });
        }

        template <Location... sites, typename Slots, typename Add, typename... Args>
        void bind_views(Slots& fields, const Add& add, Args&&... args) {
            static_assert(!StageField<Slots>);
            const auto bind = [&](auto values, const auto&... textures) {
                static_assert(sizeof...(textures) <= 1);
                const auto pair = []<typename FieldType>(FieldType& field, const auto&... handles) {
                    static_assert(std::same_as<typename FieldType::Domain, Domain> && FieldType::periodic == axes);
                    if constexpr (sizeof...(handles) == 0) return std::pair{field.read_view(), field.write_view()};
                    else return std::pair{TextureSource<FieldType>{field.read_view(), handles...}, field.write_view()};
                };
                const auto views = [&](int slot) {
                    if constexpr (sizeof...(sites) == 1 && std::is_void_v<typename decltype(fields[slot].read_view())::Lattice>) {
                        constexpr auto site = (sites, ...);
                        if constexpr (site == Location::FaceX || site == Location::EdgeX) return pair(fields[slot].x, textures[slot][0]...);
                        else if constexpr (site == Location::FaceY || site == Location::EdgeY) return pair(fields[slot].y, textures[slot][1]...);
                        else return pair(fields[slot].z, textures[slot][2]...);
                    } else return pair(fields[slot], textures[slot]...);
                };
                if constexpr (ManagedField<Slots>) {
                    static_assert(sizeof...(textures) == 0);
                    add([&fields](int slot) { return std::pair{detail::transport_input(fields, slot, slot), fields[slot].write_view()}; }, values);
                } else add([slots = std::array{views(0), views(1)}](int slot) { return slots[slot]; }, values);
            };
            if constexpr (periodic) bind(nullptr, args...);
            else {
                const auto bounded = [&](auto& values, const auto&... textures) { bind(&values, textures...); };
                bounded(std::forward<Args>(args)...);
            }
        }

        template <typename Views>
        void prepare_texture(const Views& views) const {
            if constexpr (requires { views.first.textures; }) {
                const auto fill = [&](auto field) { passive_boundary.template extension<typename decltype(field)::FieldType::Value, Axis::X>().template fill_ghost<GhostRegion::Full>(field, BoundaryValues<typename decltype(field)::FieldType::Value>{}, stream); };
                if constexpr (std::is_void_v<typename Views::second_type::Lattice>) {
                    fill(views.second.x);
                    fill(views.second.y);
                    fill(views.second.z);
                } else fill(views.second);
            }
        }

        template <CarrierTime time, typename Launch>
        void with_carrier(const Launch& launch) {
            const int n = state.current;
            if constexpr (prescribed) {
                static_assert(time == CarrierTime::Old || time == CarrierTime::New);
                launch(state.carrier.read_view());
            } else if constexpr (time == CarrierTime::Midpoint) {
                static_assert(integration == Integration::Midpoint);
                launch(faces(detail::intermediate_slot).read_view());
            } else if constexpr (time == CarrierTime::Old) launch(state.face[n].read_view());
            else if constexpr (time == CarrierTime::New) launch(state.face[1 - n].read_view());
            else launch(state.face[n].read_view(), state.face[1 - n].read_view());
        }

        template <typename Op, typename Trace, Filter filter, CarrierTime time, bool reuse, bool velocity, typename Source, typename Target, typename... Values>
        void transport(Source src, Target dst, float dt, const Values&... values) {
            const auto run = [&](auto... frames) {
                const auto apply = [&](const auto&... boundary) {
                    if constexpr (Op::corrected) {
                        typename Op::template Workspace<typename Target::FieldType, typename Target::FieldType, reuse> work(workspace.storage.data());
                        Op::template apply<Trace, filter>(src, dst, frames..., boundary..., work, dt, stream);
                    } else Op::template apply<Trace, filter>(src, dst, frames..., boundary..., dt, stream);
                };
                if constexpr (periodic) apply();
                else if constexpr (velocity) {
                    const auto at_stage = [this](const auto& value) {
                        if constexpr (integration == Integration::Midpoint && requires { value.interval(0.f, 1.f); }) return value.interval(0.f, stage.output);
                        else return value;
                    };
                    apply(velocity_boundary, at_stage(values)...);
                } else apply(passive_boundary, values...);
            };
            if constexpr (velocity) run(faces(input).read_view());
            else with_carrier<time>(run);
        }

        template <typename Action>
        void timed(StepPhase phase, Action action, unsigned index) {
            const int id = timing ? timing->begin(phase, index) : -1;
            action();
            if (timing) timing->end(id);
        }
    };
}
#endif
