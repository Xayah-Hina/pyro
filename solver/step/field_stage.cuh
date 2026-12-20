#ifndef PYRO_SOLVER_STEP_FIELD_STAGE_CUH
#define PYRO_SOLVER_STEP_FIELD_STAGE_CUH
#include "execution.cuh"
#include "solver/core/memory.cuh"
#include "solver/fluid/advection.cuh"
#include "solver/fluid/flow_boundary.cuh"
#include "solver/fluid/flux.cuh"
#include "solver/fluid/integration.cuh"
#include "solver/fluid/source.cuh"
#include "solver/fluid/trajectory.cuh"
#include "solver/fluid/types.cuh"
#include "solver/grid/boundary.cuh"
#include "solver/grid/control_volume.cuh"
#include "solver/grid/field.cuh"
#include "solver/grid/grid.cuh"
#include "solver/grid/types.cuh"
#include "solver/numerics/sampling.cuh"
#include "state.cuh"
#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <cuda/stream>
#include <functional>
#include <type_traits>
#include <utility>
#include <vector>

namespace pyro {
    enum struct CarrierTime : unsigned char { Old, New, Interpolated, Midpoint };

    template <typename State, Integration integrator>
    struct FieldStage {
        using Domain = typename State::Domain;

        template <Location site>
        struct MapGroup {
            using Coordinate                 = Field<Domain, FP32x4, site, Storage::Linear, NoGhost>;
            static constexpr auto byte_count = Coordinate::Memory::byte_count;
            std::size_t index;

            template <bool writable>
            static auto view(std::byte* storage) {
                return typename Coordinate::template View<writable>{{reinterpret_cast<float4*>(storage)}};
            }
        };

        std::size_t workspace_bytes{};
        bool cell_flux{};
        State& state;
        StepExecution& execution;
        const AdvectionBoundary<false> boundary;
        std::vector<std::function<void(StepTime)>> samples;
        std::vector<std::function<void(double)>> stage_samples;
        std::vector<std::function<float(double)>> stage_rates, split_rates;

        FieldStage(State& state, const FlowConditions& flow, StepExecution& execution)
            : state(state),
              execution(execution),
              boundary(flow) {}

        void explicit_rates(double t, float& stage_rate, float& split_rate) const {
            for (const auto& rate : stage_rates) stage_rate = std::max(stage_rate, rate(t));
            for (const auto& rate : split_rates) split_rate = std::max(split_rate, rate(t));
        }

        void sample(StepTime time) {
            for (const auto& update : samples) update(time);
        }

        void diffuse_before(StepTime time) {
            for (const auto& diffuse : before) diffuse(time);
        }

        void advance_coupled(const StageInput& stage) {
            for (const auto& update : stage_samples) update(stage.time.at(stage.scheme.input_fraction));
            for (const auto& transport : coupled) transport(stage);
        }

        void transport(StepTime time) {
            auto* scratch = execution.scratch.data();
            for (const auto& action : transports) action(time, scratch);
            for (const auto& group : groups) {
                if (group.transports.empty()) continue;
                group.trace(*this, time.dt, group.forward);
                for (const auto& action : group.transports) action(scratch + group.offset);
            }
        }

        void diffuse_after(StepTime time) {
            for (const auto& diffuse : after) diffuse(time);
        }

        void update(int next, StepTime time) {
            for (const auto& action : updates) action(next, time, execution.stream);
        }

        template <typename Op, typename Trace, CarrierTime carrier_time, Filter velocity_filter = Filter::Trilinear, ManagedField Slots>
        void use_advection(Slots& fields) {
            use_advection<Op, Trace, carrier_time, velocity_filter>(fields, fields.exterior);
        }

        template <typename Op, typename Trace, CarrierTime carrier_time, Filter velocity_filter = Filter::Trilinear, typename Slots, typename Values, typename... Textures>
        void use_advection(Slots& fields, Values& exterior, const Textures&... textures) {
            const auto views     = bind_views(fields, textures...);
            using F              = typename decltype(views(0, true).first)::FieldType;
            constexpr bool reuse = requires { typename Op::template Workspace<F, F, true>; };
            workspace_bytes      = std::max(workspace_bytes, Op::template Workspace<F, F, reuse>::byte_count);
            transports.emplace_back([this, views, &exterior](StepTime time, std::byte* scratch) {
                const int n       = state.current;
                const auto source = views(n, true);
                prepare_texture(source);
                const auto dst = views(1 - n, false).second;
                with_carrier<carrier_time>([&](auto... frames) {
                    if constexpr (Op::corrected) {
                        typename Op::template Workspace<F, F, reuse> work(scratch);
                        Op::template apply<Trace, velocity_filter>(source.first, dst, frames..., boundary, exterior, work, time.dt, execution.stream);
                    } else Op::template apply<Trace, velocity_filter>(source.first, dst, frames..., boundary, exterior, time.dt, execution.stream);
                });
            });
        }

        template <Location site, typename Trace, CarrierTime carrier_time, Filter velocity_filter = Filter::Trilinear>
            requires std::same_as<typename Trace::Domain, Domain>
        MapGroup<site> add_map_group() {
            auto& group = groups.emplace_back();
            group.trace = [](FieldStage& stage, float dt, bool forward) {
                stage.template with_carrier<carrier_time>([&](auto... frames) {
                    auto& execution = stage.execution;
                    auto* base      = execution.scratch.data();
                    Trace::template map<TraceDirection::Backward, velocity_filter>(frames..., MapGroup<site>::template view<true>(base), stage.boundary, dt, execution.stream);
                    if (forward) Trace::template map<TraceDirection::Forward, velocity_filter>(frames..., MapGroup<site>::template view<true>(base + MapGroup<site>::byte_count), stage.boundary, dt, execution.stream);
                });
            };
            return {groups.size() - 1};
        }

        template <typename Op, Location site, typename Slots, typename Values, typename... Textures>
        void use_map(MapGroup<site> key, Slots& fields, Values& exterior, const Textures&... textures) {
            auto& group          = groups[key.index];
            const auto views     = bind_views<site>(fields, textures...);
            using F              = typename decltype(views(0, true).first)::FieldType;
            constexpr bool reuse = requires { typename Op::template Workspace<F, F, true>; };
            static_assert(F::ReadView::Lattice::location == site);
            using Work = typename Op::template Workspace<F, F, reuse>;
            group.forward |= Op::corrected;
            group.work_bytes = std::max(group.work_bytes, Work::byte_count);
            group.offset     = MapGroup<site>::byte_count * (group.forward ? 2 : 1);
            workspace_bytes  = std::max(workspace_bytes, group.offset + group.work_bytes);
            group.transports.emplace_back([this, views, &exterior](std::byte* scratch) {
                const int n         = state.current;
                auto* base          = execution.scratch.data();
                const auto backward = MapGroup<site>::template view<false>(base);
                const auto source   = views(n, true);
                prepare_texture(source);
                if constexpr (Op::corrected) {
                    const auto forward = MapGroup<site>::template view<false>(base + MapGroup<site>::byte_count);
                    Work work(scratch);
                    Op::apply_mapped(source.first, views(1 - n, false).second, backward, forward, boundary, exterior, work, execution.stream);
                } else Op::apply_mapped(source.first, views(1 - n, false).second, backward, boundary, exterior, execution.stream);
            });
        }

        template <typename Op, Integration flux_integrator, CarrierTime carrier_time, typename Slots>
            requires (State::Carrier::vector_layout == VectorLayout::MAC)
        void use_flux(Slots& fields, auto& exterior) {
            cell_flux = true;
            static_assert(std::remove_reference_t<decltype(fields[0])>::location == Location::Cell);
            static_assert(carrier_time != CarrierTime::Interpolated && !StageField<Slots>);
            workspace_bytes = std::max(workspace_bytes, Op::template Workspace<std::remove_reference_t<decltype(fields[0])>, flux_integrator>::byte_count);
            transports.emplace_back([this, &fields, &exterior](StepTime time, std::byte* scratch) {
                const int n   = state.current;
                const auto bc = [&](float fraction) { return FluxBoundary::at(exterior, boundary.walls, fraction); };
                with_carrier<carrier_time>([&](auto frame) { Op::template advance<flux_integrator>(detail::transport_input(fields, n, n), fields[1 - n].write_view(), frame, time.dt, scratch, execution.stream, bc); });
            });
        }

        template <typename Op, StageField Slots, typename... Terms>
            requires (State::Carrier::vector_layout == VectorLayout::MAC)
        void use_coupled(Slots& fields, auto& exterior, Terms... terms) {
            cell_flux = true;
            static_assert(Slots::Field::location == Location::Cell);
            static_assert(integrator != Integration::Midpoint || Op::limiting == FluxLimit::None);
            workspace_bytes = std::max(workspace_bytes, Op::template Workspace<typename Slots::Field>::byte_count);
            if constexpr (integrator != Integration::Euler) fields.intermediate.emplace(execution.stream, execution.pool);
            const auto sample = []<typename Term>(const Term& term, StepTime time, float fraction) {
                if constexpr (std::invocable<const Term&, StepTime, float>) return term(time, fraction);
                else return term;
            };
            if constexpr (sizeof...(Terms))
                stage_rates.emplace_back([sample, terms...](double t) {
                    const auto rate = []<typename Term>(const Term& term) {
                        if constexpr (std::same_as<Term, Dissipation>) return term.rate;
                        else if constexpr (requires { term.template explicit_rate<typename Slots::Field>(); }) return term.template explicit_rate<typename Slots::Field>();
                        else return 0.f;
                    };
                    return (rate(sample(terms, {t, 0.f}, 0.f)) + ...);
                });
            coupled.emplace_back([this, &fields, &exterior, sample, terms...](const StageInput& stage) {
                const int n        = state.current;
                const auto src     = detail::transport_input(fields, n, stage.input_slot);
                const auto dst     = fields[stage.output_slot].write_view();
                const auto advance = [&](const auto&... active) {
                    float decay = 0.f;
                    if constexpr (Op::limiting == FluxLimit::Positive && sizeof...(Terms)) {
                        const auto sink = [&]<typename T>(const T& term) {
                            if constexpr (std::same_as<T, Dissipation>) decay += term.rate;
                        };
                        (sink(active), ...);
                    }
                    const auto bc = FluxBoundary::at(exterior, boundary.walls, stage.scheme.input_fraction);
                    Op::apply(detail::transport_input(fields, n, n), src, dst, state.carrier(stage.input_slot).read_view(), stage.scheme, stage.time.dt, execution.scratch.data(), execution.stream, bc, decay);
                    if constexpr (sizeof...(Terms)) ControlVolume<typename Slots::Field>::template launch<ContinuousSource>(execution.stream, src, dst, stage.dt(), stage.scheme.input_fraction, active...);
                };
                advance(sample(terms, stage.time, stage.scheme.input_fraction)...);
            });
        }

        template <typename Slots, typename... Terms>
        void add_update(Slots& fields, Terms... terms) {
            updates.emplace_back([&fields, terms...](int next, StepTime time, cuda::stream_ref stream) {
                const auto sample = [&]<typename Term>(const Term& term) {
                    if constexpr (std::invocable<const Term&, StepTime>) return term(time);
                    else return term;
                };
                ScalarUpdate::apply(fields[next].write_view(), time.dt, stream, sample(terms)...);
            });
        }

        template <Splitting splitting, typename Slots, typename Source>
        void use_diffusion(unsigned field_id, Slots& fields, Source source, int iterations) {
            using Op        = std::remove_cvref_t<decltype(source(StepTime{}))>;
            using F         = std::remove_reference_t<decltype(fields[0])>;
            workspace_bytes = std::max(workspace_bytes, Op::template Workspace<F>::byte_count);
            if constexpr (splitting == Splitting::Strang) fields.split.emplace(execution.stream, execution.pool);
            if constexpr (!Op::implicit) split_rates.emplace_back([source](double t) { return source(StepTime{t, 0.f}).template explicit_rate<F>(); });
            const auto diffuse = [this, &fields, source, iterations, field_id](StepTime time, bool before) {
                const int n   = state.current;
                auto* status  = execution.results.data();
                const auto op = source(time);
                if constexpr (splitting == Splitting::Strang) {
                    if (before) op.apply(fields[n].read_view(), fields.split->write_view(), .5f * time.dt, execution.scratch.data(), execution.stream, iterations, status, 0.f, .5f);
                    else op.apply(fields[1 - n].read_view(), fields[1 - n].write_view(), .5f * time.dt, execution.scratch.data(), execution.stream, iterations, status, .5f, 1.f);
                } else op.apply(fields[1 - n].read_view(), fields[1 - n].write_view(), time.dt, execution.scratch.data(), execution.stream, iterations, status, 0.f, 1.f);
                if constexpr (Op::implicit) execution.record_diffusion(StepOperation::Diffusion, before ? -1 : StageCoefficients::count(integrator), field_id);
            };
            if constexpr (splitting == Splitting::Strang) before.emplace_back([diffuse](StepTime time) { diffuse(time, true); });
            after.emplace_back([diffuse](StepTime time) { diffuse(time, false); });
        }

    private:
        struct Group {
            void (*trace)(FieldStage&, float, bool){};
            std::vector<std::function<void(std::byte*)>> transports;
            std::size_t work_bytes{}, offset{};
            bool forward{};
        };

        std::vector<Group> groups;
        std::vector<std::function<void(StepTime, std::byte*)>> transports;
        std::vector<std::function<void(const StageInput&)>> coupled;
        std::vector<std::function<void(StepTime)>> before, after;
        std::vector<std::function<void(int, StepTime, cuda::stream_ref)>> updates;

        template <Location... sites, typename Slots, typename... Textures>
        static auto bind_views(Slots& fields, const Textures&... textures) {
            static_assert(!StageField<Slots>);
            static_assert(sizeof...(textures) <= 1);
            const auto pair = []<typename FieldType>(FieldType& field, const auto&... handles) {
                static_assert(std::same_as<typename FieldType::Domain, Domain>);
                if constexpr (sizeof...(handles) == 0) return std::pair{field.read_view(), field.write_view()};
                else return std::pair{TextureSource<FieldType>{field.read_view(), handles...}, field.write_view()};
            };
            if constexpr (ManagedField<Slots>) {
                return [&fields, pair, ... handles = textures](int slot, bool source) {
                    auto& field = source && fields.split ? *fields.split : fields[slot];
                    return pair(field, handles[slot]...);
                };
            } else {
                const auto views = [&](int slot) {
                    if constexpr (sizeof...(sites) == 1 && std::is_void_v<typename decltype(fields[slot].read_view())::Lattice>) {
                        constexpr auto site = (sites, ...);
                        if constexpr (site == Location::FaceX || site == Location::EdgeX) return pair(fields[slot].x, textures[slot][0]...);
                        else if constexpr (site == Location::FaceY || site == Location::EdgeY) return pair(fields[slot].y, textures[slot][1]...);
                        else return pair(fields[slot].z, textures[slot][2]...);
                    } else return pair(fields[slot], textures[slot]...);
                };
                return [slots = std::array{views(0), views(1)}](int slot, bool) { return slots[slot]; };
            }
        }

        template <typename Views>
        void prepare_texture(const Views& views) const {
            if constexpr (requires { views.first.textures; }) {
                const auto fill = [&](auto field) { boundary.template extension<typename decltype(field)::FieldType::Value, Axis::X>().template fill_ghost<GhostRegion::Full>(field, BoundaryValues<typename decltype(field)::FieldType::Value>{}, execution.stream); };
                if constexpr (std::is_void_v<typename Views::second_type::Lattice>) {
                    fill(views.second.x);
                    fill(views.second.y);
                    fill(views.second.z);
                } else fill(views.second);
            }
        }

        template <CarrierTime carrier_time, typename Launch>
        void with_carrier(const Launch& launch) {
            const int n = state.current;
            if constexpr (carrier_time == CarrierTime::Midpoint) {
                static_assert(integrator == Integration::Midpoint);
                launch(state.trace_velocity(detail::intermediate_slot));
            } else if constexpr (carrier_time == CarrierTime::Old) launch(state.trace_velocity(n));
            else if constexpr (carrier_time == CarrierTime::New) launch(state.trace_velocity(1 - n));
            else launch(state.trace_velocity(n), state.trace_velocity(1 - n));
        }
    };
}
#endif
