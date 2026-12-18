#include "simulation.cuh"
#include "solver/fluid/buoyancy.cuh"
#include "solver/fluid/confinement.cuh"
#include "solver/fluid/diffusion.cuh"
#include "solver/fluid/flux.cuh"
#include "solver/fluid/source.cuh"
#include "solver/fluid/source_region.cuh"
#include "solver/grid/field.cuh"
#include "solver/grid/vector_field.cuh"
#include "solver/numerics/linear/solve_control.cuh"
#include "specializations.cuh"
#include "step.cuh"
#include "time_step.cuh"
#include <algorithm>
#include <array>
#include <bit>
#include <concepts>
#include <cuda/buffer>
#include <cuda/memory_pool>
#include <cuda/std/array>
#include <cuda/std/bit>
#include <cuda/stream>
#include <deque>
#include <limits>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace pyro {
    namespace {
        float3 vector3(std::array<float, 3> v) { return {v[0], v[1], v[2]}; }

        template <typename Spec, std::size_t n>
        void select(const std::array<Spec, n>& specs, const auto& value, const auto& bind, const std::string& name) {
            const bool found = [&]<std::size_t... i>(std::index_sequence<i...>) { return ((specs[i] == value && (bind.template operator()<i>(), true)) || ...); }(std::make_index_sequence<n>{});
            if (!found) throw std::runtime_error("No compiled configuration for " + name);
        }

        template <typename F>
        constexpr Precision precision = sizeof(typename F::Format::Element) == sizeof(typename F::Value) ? Precision::Single : Precision::Half;

        template <template <typename...> typename List, typename... Choices>
        bool match(std::type_identity<List<Choices...>>, const auto& bind) {
            return (bind.template operator()<Choices>() || ...);
        }

        template <typename Grid, int levels, IntergridMethod transfer, RelaxationMethod smoother, typename Beta, typename T, ColorMapping mapping>
        constexpr MultigridScheme hierarchy(std::type_identity<Multigrid<Grid, levels, transfer, smoother, Beta, T, mapping>>) {
            return {levels, transfer, smoother, std::same_as<T, double> ? Precision::Double : Precision::Single};
        }

        template <const auto& schemes>
        void select_diffusion(const DiffusionConfig& cfg, const auto& bind, const std::string& name) {
            select(
                schemes, cfg.scheme,
                [&]<std::size_t i> {
                    static constexpr auto d = schemes[i];
                    static_assert((d.method == DiffusionMethod::Explicit) == !d.implicit.has_value());
                    if constexpr (d.implicit) {
                        static_assert(d.splitting.has_value());
                        using Op = Diffusion<d.method, std::conditional_t<d.implicit->reduction == Precision::Double, double, float>, d.implicit->solver>;
                        bind.template operator()<Op, i>(FixedBudget{cfg.iterations, cfg.restart});
                    } else bind.template operator()<Diffusion<DiffusionMethod::Explicit, void>, i>(FixedBudget{});
                },
                name);
        }

        template <typename Value, typename Region>
        struct RegionalValue {
            Value value;
            Region region;

            __device__ Value operator()(float3 position) const {
                const float weight = region(position);
                auto channels      = cuda::std::bit_cast<cuda::std::array<float, sizeof(Value) / sizeof(float)>>(value);
                for (auto& channel : channels) channel *= weight;
                return cuda::std::bit_cast<Value>(channels);
            }
        };

        template <typename Advance>
        struct SimulationState {
        private:
            static constexpr bool multi = Advance::multi;
            static constexpr bool mac   = Advance::mac;
            using Cell                  = Field<typename Advance::Domain, FP32, Location::Cell, Storage::Linear, NoGhost>;

            const SimulationConfig& config;
            cuda::device_memory_pool pool{cuda::device_ref{0}};
            cuda::stream stream{cuda::device_ref{0}};
            typename Advance::StateType state{stream, pool};
            std::deque<typename compiled::Fields<Advance>::Storage> fields;
            std::optional<Cell> expansion;
            std::optional<VectorField<typename Advance::Domain, FP32, VectorLayout::MAC, Storage::Linear, NoGhost>> coefficients;
            std::variant<std::monostate, TimeStep<typename Advance::Faces, false>, TimeStep<typename Advance::Faces, true>> clock;
            const AdaptiveStep* limits                   = std::get_if<AdaptiveStep>(&config.time.step);
            const bool animated_boundary                 = std::any_of(config.domain.boundaries.begin(), config.domain.boundaries.end(), [](const auto& face) { return !face.value.keys.empty(); });
            const BoundaryValues<float> initial_boundary = boundary(0.);
            decltype(cuda::make_pinned_buffer<ExecutionStatus>(stream)) readback{cuda::make_pinned_buffer<ExecutionStatus>(stream, Advance::fixed ? 1 : 0, ExecutionStatus{})};
            Advance step;

        public:
            Simulation simulation;

            SimulationState(const SimulationConfig& cfg, const cudaUUID_t& uuid, const FlowConditions& flow)
                : config(cfg),
                  step(state, flow, cfg.velocity.prediction, stream, pool),
                  simulation(stream, uuid, cfg, state.current) {
                initialize(step.velocity.at(state.current), cfg.velocity.initial);

                configure_velocity();
                configure_pressure();
                create_fields();
                configure_forces();
                step.prepare();

                if (const auto* rate = std::get_if<float>(&cfg.pressure.expansion)) start(*rate);
                else if (const auto* samples = std::get_if<std::vector<float>>(&cfg.pressure.expansion)) {
                    expansion.emplace(stream, pool).upload(*samples, stream);
                    start(expansion->read_view());
                } else start(nullptr);
            }

        private:
            template <Shape shape, Falloff falloff>
            auto region(unsigned id, double time) const {
                const auto& g     = config.geometry[id];
                const auto center = vector3(g.center.at(time));
                const auto radii  = vector3(g.radii.at(time));
                const float width = g.width.at(time);
                if constexpr (shape == Shape::Sphere) return Sphere<falloff>{center, radii.x, width};
                else if constexpr (shape == Shape::Box) return Box<falloff>{center, radii, width};
                else if constexpr (shape == Shape::CylinderX) return Cylinder<falloff, Axis::X>{center, radii.y, radii.x, width};
                else if constexpr (shape == Shape::CylinderY) return Cylinder<falloff, Axis::Y>{center, radii.x, radii.y, width};
                else if constexpr (shape == Shape::CylinderZ) return Cylinder<falloff, Axis::Z>{center, radii.x, radii.z, width};
            }

            template <typename F>
            void initialize(F& dst, const InitialConfig& initial) {
                const auto value = [&]<std::size_t... i>(std::index_sequence<i...>) { return typename F::Value{initial.value[i]...}; }(std::make_index_sequence<field_channels<F>>{});
                if (!initial.geometry || initial.value == std::array<float, 4>{}) {
                    dst.fill(value, stream);
                    return;
                }

                static constexpr std::array shapes{Shape::Sphere, Shape::Box, Shape::CylinderX, Shape::CylinderY, Shape::CylinderZ};
                static constexpr std::array falloffs{Falloff::Hard, Falloff::Linear, Falloff::Smoothstep};
                const auto& g = config.geometry[*initial.geometry];
                select(
                    shapes, g.shape,
                    [&]<std::size_t i> {
                        select(
                            falloffs, g.falloff,
                            [&]<std::size_t j> {
                                const auto mask = region<shapes[i], falloffs[j]>(*initial.geometry, 0.);
                                dst.generate(RegionalValue{value, mask}, stream);
                            },
                            "initial falloff");
                    },
                    "initial shape");
            }

            template <typename Target>
            void start(Target target) {
                step.initialize_velocity(config.pressure.project_initial, initial_boundary, target);
                simulation.advance = [this, target](Duration duration) { advance(duration, target); };
                simulation.check   = [this] {
                    stream.sync();
                    if constexpr (Advance::fixed) readback.data()->raise();
                    else step.execution.failure.raise();
                };
            }

            template <typename Target>
            void advance(Duration duration, Target target) {
                const auto* steps    = std::get_if<unsigned>(&duration);
                const unsigned count = steps ? *steps : std::numeric_limits<unsigned>::max();
                const double end     = steps ? std::numeric_limits<double>::infinity() : std::get<double>(duration);
                for (unsigned i = 0; i < count && simulation.time < end; ++i) {
                    if (config.velocity.viscosity) step.velocity.viscosity = config.velocity.viscosity->coefficient.at(simulation.time);
                    const double remaining    = end - simulation.time;
                    const float dt            = time_step(remaining);
                    const bool last           = !steps && dt == static_cast<float>(remaining);
                    const auto values         = [this](double t) { return animated_boundary ? boundary(t) : initial_boundary; };
                    constexpr auto submission = Advance::fixed ? Submission::Async : Submission::Checked;
                    step.template advance<submission>(StepTime{simulation.time, dt}, values, target);
                    simulation.time = last ? end : simulation.time + dt;
                }
                if constexpr (Advance::fixed) step.execution.copy_status_async(*readback.data());
                simulation.step = step.execution.submitted;
            }

            float time_step(double remaining) {
                if (!limits) return StepLimits::fixed(std::get<Track<float>>(config.time.step).at(simulation.time), remaining);
                StepLimits rates{limits->max_dt.at(simulation.time), limits->displacement, limits->outflow};
                (step.velocity.split ? rates.split_rate : rates.stage_rate) = step.velocity.explicit_rate();
                for (const auto& entry : step.fields.entries) {
                    if (!entry.explicit_rate) continue;
                    auto& rate = entry.split ? rates.split_rate : rates.stage_rate;
                    rate       = std::max(rate, entry.explicit_rate(simulation.time));
                }
                const auto faces = state.face[state.current].read_view();
                if (auto* momentum = std::get_if<TimeStep<typename Advance::Faces, true>>(&clock)) return momentum->adaptive(faces, rates, remaining);
                return std::get<TimeStep<typename Advance::Faces, false>>(clock).adaptive(faces, rates, remaining);
            }

            BoundaryValues<float> boundary(double at) const {
                return BoundaryValues<float>::generate([&](int i) { return config.domain.boundaries[i].value.at(at); });
            }

            void configure_pressure() {
                auto& pressure   = step.pressure;
                const auto& cfg  = config.pressure;
                const auto& bc   = pressure.projection.boundary.pressure;
                const bool found = match(std::type_identity<typename Advance::PressureType::Choices>{}, [&]<typename Method> {
                    using Real        = decltype(typename Method::Report{}.true_rms);
                    using System      = typename Method::Problem;
                    constexpr bool mg = Method::algorithm == LinearMethod::Multigrid || Method::algorithm == LinearMethod::MGPCG;
                    if (cfg.scheme.method != Method::algorithm || cfg.scheme.reduction != (std::same_as<Real, double> ? Precision::Double : Precision::Single)) return false;
                    if constexpr (mg) {
                        if (cfg.scheme.multigrid != hierarchy(std::type_identity<System>{})) return false;
                    } else if (cfg.scheme.multigrid) return false;
                    const auto budget = [&] {
                        if constexpr (Advance::fixed) return FixedBudget{cfg.iterations, cfg.restart};
                        else {
                            const auto& t = *cfg.tolerance;
                            return Tolerance<Real>{Real(t.absolute), Real(t.relative), cfg.iterations, t.interval, cfg.restart};
                        }
                    }();
                    if constexpr (mg) {
                        constexpr auto h = hierarchy(std::type_identity<System>{});
                        typename System::Smoothing smoothing{cfg.sweeps, cfg.coarse_steps, h.smoother == RelaxationMethod::RedBlackGaussSeidel ? 1.f : cfg.omega};
                        if constexpr (std::same_as<typename Advance::PressureType::Operator::Beta, float>) pressure.configure(Method{System(bc, std::get<float>(cfg.coefficient), smoothing), budget}, cfg.guess);
                        else pressure.configure(Method{System(bc, smoothing), budget}, cfg.guess);
                    } else {
                        const auto matrix = [&] {
                            if constexpr (std::same_as<typename System::Beta, float>) return System(bc, std::get<float>(cfg.coefficient));
                            else if constexpr (System::constant_coefficient) return System(bc);
                            else {
                                auto& beta       = coefficients.emplace(stream, pool);
                                const auto& data = std::get<FaceCoefficients>(cfg.coefficient);
                                beta.x.upload(data[0], stream);
                                beta.y.upload(data[1], stream);
                                beta.z.upload(data[2], stream);
                                return System(bc, beta.read_view());
                            }
                        }();
                        pressure.configure(Method{matrix, budget}, cfg.guess);
                    }
                    return true;
                });
                if (!found) throw std::runtime_error("No compiled pressure solver");
            }

            void configure_velocity() {
                auto& velocity            = step.velocity;
                velocity.exterior.current = velocity.sample(config.domain, 0.);
                velocity.exterior.next    = velocity.exterior.current;
                if (std::any_of(config.domain.boundaries.begin(), config.domain.boundaries.end(), [](const auto& face) { return !face.velocity.keys.empty(); })) velocity.animated_exterior = &config.domain;
                const auto& v          = config.velocity;
                const bool independent = v.prediction == Prediction::Independent;
                if (const auto* characteristic = std::get_if<CharacteristicConfig>(&v.transport)) {
                    select(
                        compiled::Velocity<Advance>::characteristic, *characteristic,
                        [&]<std::size_t i> {
                            static constexpr auto t = compiled::Velocity<Advance>::characteristic[i];
                            static_assert(!t.texture);
                            static constexpr bool reuse = t.method == AdvectionMethod::BFECC && std::same_as<typename Advance::Faces::Format, FP32>;
                            velocity.template use_advection<Advection<t.method, t.filter, t.limiter, 2>, Trajectory<typename Advance::Domain, t.trace, t.segments>, t.velocity_filter, reuse>();
                            if constexpr (!mac)
                                if (independent) velocity.template use_face_advection<Advection<t.method, t.filter, t.limiter, 2>, Trajectory<typename Advance::Domain, t.trace, t.segments>, t.velocity_filter, reuse>();
                            if (limits) clock.template emplace<TimeStep<typename Advance::Faces, false>>(stream, pool);
                        },
                        "velocity transport");
                } else {
                    select(
                        compiled::Velocity<Advance>::momentum, std::get<MomentumConfig>(v.transport),
                        [&]<std::size_t i> {
                            static constexpr auto t = compiled::Velocity<Advance>::momentum[i];
                            using Op                = Momentum<t.reconstruction, t.form, t.slope, FluxStorage::Recomputed>;
                            velocity.template use_momentum<Op>();
                            if (limits) clock.template emplace<TimeStep<typename Advance::Faces, true>>(stream, pool);
                        },
                        "momentum transport");
                }
                if (!v.viscosity) return;

                const auto& visc = *v.viscosity;
                select_diffusion<compiled::Velocity<Advance>::viscosity>(
                    visc,
                    [&]<typename Op, std::size_t i>(auto budget) {
                        constexpr auto d = compiled::Velocity<Advance>::viscosity[i];
                        velocity.template use_viscosity<Op>(visc.coefficient.at(0.), d.splitting, budget);
                    },
                    "viscosity");
            }

            void configure_forces() {
                auto& forces = step.forces;
                if (config.confinement) forces.use_confinement(*config.confinement);
                const bool together = config.confinement && config.buoyancy && config.confinement->phase == config.buoyancy->phase;
                if (config.buoyancy) {
                    const auto& b = *config.buoyancy;
                    select(
                        compiled::Velocity<Advance>::buoyancy, b.spec,
                        [&]<std::size_t i> {
                            constexpr auto spec = compiled::Velocity<Advance>::buoyancy[i];
                            const auto attach   = [&]<typename... Slots>(FieldState<Slots>&... input) {
                                if constexpr (((Slots::Field::location == Location::Cell && field_channels<typename Slots::Field> == 1) && ...)) forces.template add_buoyancy<spec.mode, spec.direction>(b, together, input.fields...);
                                else throw std::runtime_error("Buoyancy requires cell scalars");
                            };
                            if constexpr (spec.mode == BuoyancyMode::Combined) std::visit(attach, fields[b.smoke], fields[b.temperature]);
                            else std::visit(attach, fields[spec.mode == BuoyancyMode::Smoke ? b.smoke : b.temperature]);
                        },
                        "buoyancy");
                }
                if (config.confinement && !together) forces.add(config.confinement->phase, *forces.confinement);
                for (const auto& drive : config.drives) {
                    const auto& g = config.geometry[drive.geometry];
                    select(
                        compiled::Velocity<Advance>::drives, compiled::Drive{g.shape, g.falloff, drive.mode},
                        [&]<std::size_t i> {
                            constexpr auto spec = compiled::Velocity<Advance>::drives[i];
                            auto mask           = region<spec.shape, spec.falloff>(drive.geometry, 0.);
                            if (drive.phase != Phase::Final && spec.mode == VelocityMode::Set) throw std::runtime_error("Set velocity requires final phase");
                            const bool animated = !drive.value.keys.empty() || !drive.rate.keys.empty() || !g.center.keys.empty() || !g.radii.keys.empty() || !g.width.keys.empty();
                            VelocitySource<spec.mode, float3, decltype(mask)> term{vector3(drive.value.at(0.)), mask, drive.rate.at(0.)};
                            forces.template add_drive<spec.mode>(drive.phase, term, [this, &drive, animated](auto& term, double t) {
                                if (!animated) return;
                                constexpr auto s = compiled::Velocity<Advance>::drives[i];
                                term.value       = vector3(drive.value.at(t));
                                term.mask        = region<s.shape, s.falloff>(drive.geometry, t);
                                term.rate        = drive.rate.at(t);
                            });
                        },
                        "velocity drive");
                }
            }

            void create_fields() {
                for (unsigned id = 0; id < config.fields.size(); ++id) {
                    const auto& cfg   = config.fields[id];
                    const auto* trace = std::get_if<CharacteristicConfig>(&cfg.transport);
                    const auto* flux  = std::get_if<FluxConfig>(&cfg.transport);
                    const bool found  = match(std::type_identity<typename compiled::Fields<Advance>::Storage>{}, [&]<typename Candidate> {
                        using Slots = typename Candidate::SlotsType;
                        if (cfg.site != Slots::Field::location || cfg.storage != Slots::Field::layout || cfg.precision != precision<typename Slots::Field> || cfg.channels != field_channels<typename Slots::Field>) return false;
                        if ((flux && flux->coupled) != Slots::stage_coupled) return false;
                        const auto supports = [](const auto& methods, const auto& value) { return std::find(methods.begin(), methods.end(), value) != methods.end(); };
                        if (trace && !supports(compiled::Transport<Advance, Slots>::characteristic, *trace)) return false;
                        if (flux && !supports(compiled::Transport<Advance, Slots>::flux, *flux)) return false;
                        if (cfg.diffusion && !supports(compiled::Transport<Advance, Slots>::diffusion, cfg.diffusion->scheme)) return false;
                        auto& field = std::get<Candidate>(fields.emplace_back(std::in_place_type<Candidate>, multi, stream, pool));
                        initialize(field.fields[state.current], cfg.initial);
                        configure_field(id, field);
                        return true;
                    });
                    if (!found) throw std::runtime_error("No compiled field configuration for " + cfg.name);
                }
            }

            template <std::size_t i, typename Slots>
            void configure_advection(auto& entry, FieldState<Slots>& field) {
                auto& slots                 = field.fields;
                static constexpr auto t     = compiled::Transport<Advance, Slots>::characteristic[i];
                using Op                    = Advection<t.method, t.filter, t.limiter, 2>;
                static constexpr bool reuse = t.method == AdvectionMethod::BFECC && detail::LinearPrediction<typename Slots::Field>;
                if constexpr (t.texture) {
                    const auto desc   = TextureSampler<typename Slots::Field>::descriptor();
                    const auto first  = field.textures[0].emplace((slots.half ? *slots.half : slots[0]).storage.array, desc).texture;
                    const auto second = slots.half ? first : field.textures[1].emplace(slots[1].storage.array, desc).texture;
                    const std::array textures{first, second};
                    step.fields.template use_advection<Op, Trajectory<typename Advance::Domain, t.trace, t.segments>, t.velocity_filter, t.carrier, reuse>(entry, slots, field.exterior, textures);
                } else step.fields.template use_advection<Op, Trajectory<typename Advance::Domain, t.trace, t.segments>, t.velocity_filter, t.carrier, reuse>(entry, slots, field.exterior);
            }

            template <typename Slots>
            void configure_field(unsigned id, FieldState<Slots>& field) {
                const auto& cfg = config.fields[id];
                auto& slots     = field.fields;
                auto& output    = simulation.fields.emplace_back();
                FieldView view{.lower = Slots::Field::GhostLayers::lower, .site = Slots::Field::location, .precision = precision<typename Slots::Field>, .storage = Slots::Field::layout, .channels = field_channels<typename Slots::Field>};
                if constexpr (Slots::Field::layout != Storage::Array) {
                    view.row_stride   = Slots::Field::Memory::stride_y;
                    view.slice_stride = Slots::Field::Memory::stride_z;
                }
                for (int i = 0; i < 2; ++i) {
                    const auto read = slots[i].read_view();
                    if constexpr (Slots::Field::layout == Storage::Array) view.surface = read.memory.surface;
                    else view.data = read.memory.data;
                    output[i] = view;
                }

                auto& entry = step.fields.add(field, cfg);
                if (cfg.diffusion) configure_diffusion(entry, field, *cfg.diffusion);
                if (const auto* trace = std::get_if<CharacteristicConfig>(&cfg.transport)) {
                    select(compiled::Transport<Advance, Slots>::characteristic, *trace, [&]<std::size_t i> { configure_advection<i>(entry, field); }, cfg.name + " transport");
                } else {
                    select(
                        compiled::Transport<Advance, Slots>::flux, std::get<FluxConfig>(cfg.transport),
                        [&]<std::size_t i> {
                            constexpr auto t = compiled::Transport<Advance, Slots>::flux[i];
                            using Op         = Flux<t.scheme.reconstruction, t.scheme.slope, FluxStorage::Recomputed, t.limit, t.scheme.form>;
                            if constexpr (Slots::stage_coupled) {
                                if (field.decay && cfg.decay_phase == Phase::Stage) step.fields.template use_coupled<Op>(entry, slots, field.exterior.current, *field.decay);
                                else step.fields.template use_coupled<Op>(entry, slots, field.exterior.current);
                            } else step.fields.template use_flux<Op, t.integration, t.carrier>(entry, slots, field.exterior);
                        },
                        cfg.name + " flux");
                }
                if constexpr (Slots::Field::location == Location::Cell && field_channels<typename Slots::Field> == 1) configure_sources(entry, field, cfg);
                else if (cfg.half_life || std::any_of(config.emitters.begin(), config.emitters.end(), [id](const auto& e) { return e.field == id; })) throw std::runtime_error("Updates require cell scalars");
            }

            template <typename Slots>
            void configure_diffusion(auto& entry, FieldState<Slots>& field, const DiffusionConfig& cfg) {
                select_diffusion<compiled::Transport<Advance, Slots>::diffusion>(
                    cfg,
                    [&]<typename Op, std::size_t i>(auto budget) {
                        constexpr auto d      = compiled::Transport<Advance, Slots>::diffusion[i];
                        const auto values     = [&cfg](double t) { return BoundaryValues<float>::generate([&](int i) { return cfg.values[i].at(t); }); };
                        const auto initial    = values(0.);
                        const auto conditions = BoundaryConditions::generate([&](int i) { return FaceCondition{cfg.condition[i], cfg.a[i], cfg.b[i]}; });
                        const bool animated   = std::any_of(cfg.values.begin(), cfg.values.end(), [](const auto& v) { return !v.keys.empty(); });
                        const auto source     = [&cfg, initial, conditions, values, animated](StepTime time) { return Op{cfg.coefficient.at(time.start), {conditions, animated ? values(time.start) : initial, animated ? values(time.at(1.f)) : initial}}; };
                        if constexpr (!d.splitting) step.fields.add_stage_source(entry, field.fields, [source](StepTime time, float) { return source(time); });
                        else step.fields.template use_diffusion<*d.splitting>(entry, field.fields, source, budget);
                        if constexpr (!Op::implicit)
                            if (limits) entry.explicit_rate = [source](double t) { return source({t, 0.f}).template explicit_rate<typename Slots::Field>(); };
                    },
                    "field diffusion");
            }

            template <typename Slots>
            void configure_sources(auto& entry, FieldState<Slots>& field, const FieldConfig& cfg) {
                if (!Slots::stage_coupled && cfg.half_life && cfg.decay_phase == Phase::Stage) throw std::runtime_error("Stage dissipation requires coupled flux");
                const auto count       = std::count_if(config.emitters.begin(), config.emitters.end(), [&](const auto& e) { return e.field == entry.id && e.phase == Phase::After; });
                const bool decay_after = field.decay && cfg.decay_phase != Phase::Stage;
                const auto decay       = [&field](StepTime) { return *field.decay; };
                if (decay_after && count != 1 && config.time.decay_first) step.fields.add_update(entry, field.fields, decay);
                for (const auto& source : config.emitters) {
                    if (source.field != entry.id) continue;
                    const auto& g = config.geometry[source.geometry];
                    select(
                        compiled::Transport<Advance, Slots>::sources, compiled::Source{g.shape, g.falloff, source.mode},
                        [&]<std::size_t i> {
                            constexpr auto spec = compiled::Transport<Advance, Slots>::sources[i];
                            auto mask           = region<spec.shape, spec.falloff>(source.geometry, 0.);
                            const ScalarSource<spec.mode, decltype(mask), float> initial{mask, source.value.at(0.), source.rate.at(0.)};
                            const bool animated = !source.value.keys.empty() || !source.rate.keys.empty() || !g.center.keys.empty() || !g.radii.keys.empty() || !g.width.keys.empty();
                            const auto term     = [this, &source, initial, animated](double t) {
                                if (!animated) return initial;
                                constexpr auto s = compiled::Transport<Advance, Slots>::sources[i];
                                auto value       = initial;
                                value.mask       = region<s.shape, s.falloff>(source.geometry, t);
                                value.value      = source.value.at(t);
                                value.rate       = source.rate.at(t);
                                return value;
                            };
                            if (source.phase == Phase::Stage) {
                                if constexpr (Slots::stage_coupled && (spec.mode == SourceMode::Add || spec.mode == SourceMode::Relax || spec.mode == SourceMode::Multiply)) step.fields.add_stage_source(entry, field.fields, [term](StepTime time, float input) { return term(time.at(input)); });
                                else throw std::runtime_error("Stage source requires coupled flux and a rate");
                                return;
                            }
                            const auto emit = [term](StepTime time) { return term(time.at(1.f)); };
                            if (decay_after && count == 1) {
                                if (config.time.decay_first) step.fields.add_update(entry, field.fields, decay, emit);
                                else step.fields.add_update(entry, field.fields, emit, decay);
                            } else step.fields.add_update(entry, field.fields, emit);
                        },
                        cfg.name + " source");
                }
                if (decay_after && count != 1 && !config.time.decay_first) step.fields.add_update(entry, field.fields, decay);
            }
        };
    }

    Simulation::Simulation(cuda::stream_ref stream, const cudaUUID_t& uuid, const SimulationConfig& config, const int& current)
        : stream(stream),
          uuid(std::bit_cast<std::array<unsigned char, 16>>(uuid)),
          domain(config.domain.geometry),
          layout(config.velocity.layout),
          stop(config.time.stop),
          current(current) {}

    void Simulation::run(const SimulationConfig& config, const std::function<void(Simulation&)>& execute) {
        const auto device = cudaSetDevice(0);
        if (device != cudaSuccess) throw std::runtime_error(cudaGetErrorString(device));
        cudaDeviceProp gpu{};
        const auto status = cudaGetDeviceProperties(&gpu, 0);
        if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));

        const auto& domain   = config.domain;
        const auto& geometry = domain.geometry;
        const auto& velocity = config.velocity;
        const auto launch    = [&]<typename Advance> {
            constexpr auto n = Advance::Domain::resolution;
            constexpr auto o = Advance::Domain::origin;
            constexpr auto e = Advance::Domain::physical_extent;
            if (geometry.resolution != std::array{n.x, n.y, n.z} || geometry.origin != std::array<float, 3>{o.x, o.y, o.z} || geometry.extent != std::array<float, 3>{e.x, e.y, e.z}) return false;
            if (config.time.integration != Advance::integrator) return false;
            if (velocity.layout != Advance::Velocity::vector_layout || velocity.storage != Advance::Velocity::layout || velocity.packed != Advance::Velocity::is_packed) return false;
            if (velocity.precision != precision<typename Advance::Faces::X>) return false;
            const auto& pressure = config.pressure;
            if (Advance::fixed == pressure.tolerance.has_value()) return false;
            if (std::holds_alternative<float>(pressure.coefficient) != std::same_as<typename Advance::PressureType::Operator::Beta, float>) return false;
            if (std::holds_alternative<FaceCoefficients>(pressure.coefficient) == Advance::PressureType::Operator::constant_coefficient) return false;
            const auto conditions = FlowConditions::generate([&](int i) {
                const auto& f = domain.boundaries[i];
                return FlowFace{f.kind, f.a, f.b};
            });
            SimulationState<Advance> state(config, gpu.uuid, conditions);
            execute(state.simulation);
            return true;
        };
        if (!match(std::type_identity<compiled::Steps>{}, launch)) throw std::runtime_error("No compiled step for this domain, velocity, integration and pressure operator");
    }
}
