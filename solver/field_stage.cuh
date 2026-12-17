#ifndef PYRO_SOLVER_FIELD_STAGE_CUH
#define PYRO_SOLVER_FIELD_STAGE_CUH
#include "config.cuh"
#include "solver/fluid/source.cuh"
#include "velocity_stage.cuh"
#include <array>
#include <deque>
#include <functional>
#include <optional>
#include <utility>
#include <vector>

namespace pyro {
    template <typename Slots>
    struct FieldState {
        using SlotsType = Slots;
        typename Slots::Field storage[2];
        Slots fields;
        AdvectionValues<typename Slots::Field::Value> exterior{};
        std::optional<Dissipation> decay;
        std::array<std::optional<Texture>, 2> textures;

        FieldState(bool multi, cuda::stream_ref stream, cuda::device_memory_pool& pool)
            : storage{{stream, pool}, {stream, pool}},
              fields(storage, multi, stream, pool) {}

        static auto sample(const FieldConfig& config, double time) {
            using F = typename Slots::Field;
            return BoundaryValues<typename F::Value>::generate([&](int i) -> typename F::Value {
                const auto q = config.exterior[i].at(time);
                if constexpr (field_channels<F> == 1) return q[0];
                else if constexpr (field_channels<F> == 2) return {q[0], q[1]};
                else return {q[0], q[1], q[2], q[3]};
            });
        }

        void initialize_parameters(const FieldConfig& config) {
            exterior.current = sample(config, 0.);
            exterior.next    = exterior.current;
            if (config.half_life) decay = Dissipation::half_life(config.half_life->at(0.));
        }
    };

    template <typename Velocity>
    struct FieldStage {
        using Domain = typename Velocity::Domain;

        struct Entry {
            unsigned id;
            std::function<void(FieldStage&, StepTime, std::byte*)> transport;
            std::function<void(FieldStage&, const StageInput&)> coupled;
            std::vector<std::function<void(int, const StageInput&, cuda::stream_ref)>> terms;
            std::function<void(StepExecution&, int, StepTime, bool)> diffuse;
            std::optional<Splitting> split;
            std::function<float(double)> explicit_rate;
            std::vector<std::function<void(int, StepTime, cuda::stream_ref)>> updates;
            std::function<void(StepTime)> sample;
            std::function<void(double)> sample_stage;
            bool mapped{};
        };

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

        std::size_t workspace_bytes{}, report_bytes{};
        bool has_coupled{}, has_diffusion{}, has_updates{};
        std::deque<Entry> entries;
        Velocity& velocity;
        const AdvectionBoundary<false> boundary;

        FieldStage(Velocity& velocity, const FlowConditions& flow)
            : velocity(velocity),
              boundary(flow) {}

        void begin_step(StepTime time) {
            auto& execution = velocity.execution;
            for (const auto& entry : entries) {
                if (entry.sample) entry.sample(time);
                if (entry.split != Splitting::Strang) continue;
                entry.diffuse(execution, velocity.state.current, time, true);
            }
        }

        void advance_coupled(const StageInput& stage) {
            if (!has_coupled) return;
            for (const auto& entry : entries) {
                if (!entry.coupled) continue;
                if (entry.sample_stage) entry.sample_stage(stage.time.at(stage.scheme.input));
                entry.coupled(*this, stage);
                for (const auto& term : entry.terms) term(velocity.state.current, stage, velocity.execution.stream);
            }
        }

        void transport(StepTime time) {
            auto* scratch = velocity.execution.scratch.data();
            for (const auto& entry : entries)
                if (!entry.coupled && !entry.mapped) entry.transport(*this, time, scratch);
            for (const auto& group : groups) {
                if (group.entries.empty()) continue;
                group.trace(*this, time.dt, group.forward);
                for (const auto* entry : group.entries) entry->transport(*this, time, scratch + group.offset);
            }
        }

        void diffuse_after(StepTime time) {
            if (!has_diffusion) return;
            for (const auto& entry : entries) {
                if (!entry.diffuse) continue;
                entry.diffuse(velocity.execution, velocity.state.current, time, false);
            }
        }

        void update(int next, StepTime time) {
            if (!has_updates) return;
            for (const auto& entry : entries)
                for (const auto& update : entry.updates) update(next, time, velocity.execution.stream);
        }

        Entry& add() { return entries.emplace_back(Entry{.id = static_cast<unsigned>(entries.size())}); }

        template <typename Slots>
        Entry& add(FieldState<Slots>& field, const FieldConfig& config) {
            auto& entry = add();
            field.initialize_parameters(config);
            const bool exterior = std::any_of(config.exterior.begin(), config.exterior.end(), [](const auto& e) { return !e.keys.empty(); });
            const bool decay    = config.half_life && !config.half_life->keys.empty();
            if (exterior || decay) {
                entry.sample = [&config, &field, exterior, decay](StepTime time) {
                    if (exterior && !Slots::stage_coupled) field.exterior = {field.sample(config, time.start), field.sample(config, time.at(1.f))};
                    if (decay && config.decay_phase != Phase::Stage) field.decay = Dissipation::half_life(config.half_life->at(time.at(1.f)));
                };
                if constexpr (Slots::stage_coupled)
                    entry.sample_stage = [&config, &field, exterior, decay](double t) {
                        if (exterior) field.exterior.current = field.sample(config, t);
                        if (decay && config.decay_phase == Phase::Stage) field.decay = Dissipation::half_life(config.half_life->at(t));
                    };
            }
            return entry;
        }

        template <typename Op, typename Trace, Filter filter, CarrierTime carrier, bool reuse, typename Slots, typename Values, typename... Textures>
        void use_advection(Entry& entry, Slots& fields, Values& exterior, const Textures&... textures) {
            const auto views = bind_views(fields, textures...);
            using F          = typename decltype(views(0, true).first)::FieldType;
            workspace_bytes  = std::max(workspace_bytes, Op::template Workspace<F, F, reuse>::byte_count);
            entry.transport  = [views, &exterior](FieldStage& stage, StepTime time, std::byte* scratch) {
                const int n       = stage.velocity.state.current;
                const auto source = views(n, true);
                stage.prepare_texture(source);
                const auto dst = views(1 - n, false).second;
                stage.template with_carrier<carrier>([&](auto... frames) {
                    if constexpr (Op::corrected) {
                        typename Op::template Workspace<F, F, reuse> work(scratch);
                        Op::template apply<Trace, filter>(source.first, dst, frames..., stage.boundary, exterior, work, time.dt, stage.velocity.execution.stream);
                    } else Op::template apply<Trace, filter>(source.first, dst, frames..., stage.boundary, exterior, time.dt, stage.velocity.execution.stream);
                });
            };
        }

        template <Location site, typename Trace, Filter filter, CarrierTime carrier>
            requires std::same_as<typename Trace::Domain, Domain>
        MapGroup<site> add_map_group() {
            auto& group = groups.emplace_back();
            group.trace = [](FieldStage& stage, float dt, bool forward) {
                stage.template with_carrier<carrier>([&](auto... frames) {
                    auto& execution = stage.velocity.execution;
                    auto* base      = execution.scratch.data();
                    Trace::template map<TraceDirection::Backward, filter>(frames..., MapGroup<site>::template view<true>(base), stage.boundary, dt, execution.stream);
                    if (forward) Trace::template map<TraceDirection::Forward, filter>(frames..., MapGroup<site>::template view<true>(base + MapGroup<site>::byte_count), stage.boundary, dt, execution.stream);
                });
            };
            return {groups.size() - 1};
        }

        template <typename Op, bool reuse, Location site, typename Slots, typename Values, typename... Textures>
        void use_map(Entry& entry, MapGroup<site> key, Slots& fields, Values& exterior, const Textures&... textures) {
            auto& group      = groups[key.index];
            const auto views = bind_views<site>(fields, textures...);
            using F          = typename decltype(views(0, true).first)::FieldType;
            static_assert(F::ReadView::Lattice::location == site);
            using Work = typename Op::template Workspace<F, F, reuse>;
            group.forward |= Op::corrected;
            group.work_bytes = std::max(group.work_bytes, Work::byte_count);
            group.offset     = MapGroup<site>::byte_count * (group.forward ? 2 : 1);
            workspace_bytes  = std::max(workspace_bytes, group.offset + group.work_bytes);
            group.entries.push_back(&entry);
            entry.mapped    = true;
            entry.transport = [views, &exterior](FieldStage& stage, StepTime, std::byte* scratch) {
                const int n         = stage.velocity.state.current;
                auto& execution     = stage.velocity.execution;
                auto* base          = execution.scratch.data();
                const auto backward = MapGroup<site>::template view<false>(base);
                const auto source   = views(n, true);
                stage.prepare_texture(source);
                if constexpr (Op::corrected) {
                    const auto forward = MapGroup<site>::template view<false>(base + MapGroup<site>::byte_count);
                    Work work(scratch);
                    Op::apply_mapped(source.first, views(1 - n, false).second, backward, forward, stage.boundary, exterior, work, execution.stream);
                } else Op::apply_mapped(source.first, views(1 - n, false).second, backward, stage.boundary, exterior, execution.stream);
            };
        }

        template <typename Op, Integration method, CarrierTime carrier, typename Slots>
        void use_flux(Entry& entry, Slots& fields, auto& exterior) {
            static_assert(std::remove_reference_t<decltype(fields[0])>::location == Location::Cell);
            static_assert(carrier != CarrierTime::Interpolated && !StageField<Slots>);
            workspace_bytes = std::max(workspace_bytes, Op::template byte_count<method, std::remove_reference_t<decltype(fields[0])>>());
            entry.transport = [&fields, &exterior](FieldStage& stage, StepTime time, std::byte* scratch) {
                const int n   = stage.velocity.state.current;
                const auto bc = [&](float fraction) {
                    if constexpr (requires { exterior.interval(0.f, fraction); }) return FluxBoundary{exterior.interval(0.f, fraction).next, stage.boundary.walls};
                    else return FluxBoundary{exterior, stage.boundary.walls};
                };
                stage.template with_carrier<carrier>([&](auto frame) { Op::template advance<method>(detail::transport_input(fields, n, n), fields[1 - n].write_view(), frame, time.dt, scratch, stage.velocity.execution.stream, bc); });
            };
        }

        template <typename Op, StageField Slots, typename... Terms>
        void use_coupled(Entry& entry, Slots& fields, auto& exterior, Terms&... terms) {
            static_assert(std::remove_reference_t<decltype(fields[0])>::location == Location::Cell);
            static_assert(Velocity::integrator != Integration::Midpoint || Op::limiting == FluxLimit::None);
            workspace_bytes = std::max(workspace_bytes, Op::template Workspace<typename Slots::Field>::byte_count);
            has_coupled     = true;
            entry.coupled   = [&fields, &exterior, &terms...](FieldStage& owner, const StageInput& stage) {
                auto& v        = owner.velocity;
                const auto n   = v.state.current;
                const auto src = detail::transport_input(fields, n, stage.input == detail::split_slot ? n : stage.input);
                const auto dst = fields[stage.output].write_view();
                float decay    = 0.f;
                if constexpr (Op::limiting == FluxLimit::Positive && sizeof...(Terms)) {
                    const auto sink = [&]<typename T>(const T& term) {
                        if constexpr (std::same_as<T, Dissipation>) decay += term.rate;
                    };
                    (sink(terms), ...);
                }
                Op::apply(detail::transport_input(fields, n, n), src, dst, v.faces(stage.input).read_view(), stage.scheme, stage.time.dt, v.execution.scratch.data(), v.execution.stream, {exterior, owner.boundary.walls}, decay);
                if constexpr (sizeof...(Terms)) ControlVolume<typename Slots::Field>::template launch<ContinuousSource>(v.execution.stream, src, dst, stage.dt(), stage.scheme.input, terms...);
            };
        }

        template <StageField Slots, typename Term>
        void add_stage_source(Entry& entry, Slots& fields, Term term) {
            entry.terms.emplace_back([&fields, term](int n, const StageInput& stage, cuda::stream_ref stream) {
                const auto src = detail::transport_input(fields, n, stage.input == detail::split_slot ? n : stage.input);
                ControlVolume<typename Slots::Field>::template launch<ContinuousSource>(stream, src, fields[stage.output].write_view(), stage.dt(), stage.scheme.input, term(stage.time, stage.scheme.input));
            });
        }

        template <typename Slots, typename... Terms>
        void add_update(Entry& entry, Slots& fields, Terms... terms) {
            has_updates = true;
            entry.updates.emplace_back([&fields, terms...](int next, StepTime time, cuda::stream_ref stream) { ScalarUpdate::apply(fields[next].write_view(), time.dt, stream, terms(time)...); });
        }

        template <Splitting splitting, typename Slots, typename Source>
        void use_diffusion(Entry& entry, Slots& fields, Source source, auto budget) {
            using Op        = std::remove_cvref_t<decltype(source(StepTime{}))>;
            using F         = std::remove_reference_t<decltype(fields[0])>;
            workspace_bytes = std::max(workspace_bytes, Op::template Workspace<F>::byte_count());
            if constexpr (Op::implicit) report_bytes = std::max(report_bytes, sizeof(typename Op::Report));
            if constexpr (splitting == Splitting::Strang) fields.half.emplace(velocity.execution.stream, velocity.execution.pool);
            entry.split   = splitting;
            has_diffusion = true;
            entry.diffuse = [&fields, source, budget, id = entry.id](StepExecution& execution, int n, StepTime time, bool before) {
                auto* report  = reinterpret_cast<typename Op::Report*>(execution.diffusion.data());
                const auto op = source(time);
                if constexpr (splitting == Splitting::Strang) {
                    if (before) op.apply(fields[n].read_view(), fields.half->write_view(), .5f * time.dt, execution.scratch.data(), execution.stream, budget, report, 0.f, .5f);
                    else op.apply(fields[1 - n].read_view(), fields[1 - n].write_view(), .5f * time.dt, execution.scratch.data(), execution.stream, budget, report, .5f, 1.f);
                } else op.apply(fields[1 - n].read_view(), fields[1 - n].write_view(), time.dt, execution.scratch.data(), execution.stream, budget, report, 0.f, 1.f);
                if constexpr (Op::implicit) execution.template record_diffusion<typename Op::Report>(StepOperation::Diffusion, before ? -1 : Stage::count(Velocity::integrator), id);
            };
        }

        struct Group {
            void (*trace)(FieldStage&, float, bool){};
            std::vector<Entry*> entries;
            std::size_t work_bytes{}, offset{};
            bool forward{};
        };

        std::vector<Group> groups;

    private:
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
                    auto& field = source && fields.half ? *fields.half : fields[slot];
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
                const auto fill = [&](auto field) { boundary.template extension<typename decltype(field)::FieldType::Value, Axis::X>().template fill_ghost<GhostRegion::Full>(field, BoundaryValues<typename decltype(field)::FieldType::Value>{}, velocity.execution.stream); };
                if constexpr (std::is_void_v<typename Views::second_type::Lattice>) {
                    fill(views.second.x);
                    fill(views.second.y);
                    fill(views.second.z);
                } else fill(views.second);
            }
        }

        template <CarrierTime time, typename Launch>
        void with_carrier(const Launch& launch) {
            const int n = velocity.state.current;
            if constexpr (time == CarrierTime::Midpoint) {
                static_assert(Velocity::integrator == Integration::Midpoint);
                launch(velocity.faces(detail::intermediate_slot).read_view());
            } else if constexpr (time == CarrierTime::Old) launch(velocity.state.face[n].read_view());
            else if constexpr (time == CarrierTime::New) launch(velocity.state.face[1 - n].read_view());
            else launch(velocity.state.face[n].read_view(), velocity.state.face[1 - n].read_view());
        }
    };
}
#endif
