#ifndef PYRO_SOLVER_SETUP_BIND_CUH
#define PYRO_SOLVER_SETUP_BIND_CUH
#include "config.cuh"
#include "solver/fluid/buoyancy.cuh"
#include "solver/fluid/confinement.cuh"
#include "solver/fluid/diffusion.cuh"
#include "solver/fluid/flux.cuh"
#include "solver/fluid/source.cuh"
#include "solver/fluid/source_region.cuh"
#include "solver/fluid/types.cuh"
#include "solver/grid/field.cuh"
#include "solver/grid/types.cuh"
#include "solver/grid/vector_field.cuh"
#include "solver/numerics/linear/solve_control.cuh"
#include "solver/numerics/types.cuh"
#include "solver/step.cuh"
#include "solver/step/types.cuh"
#include "specializations.cuh"
#include <algorithm>
#include <array>
#include <concepts>
#include <cuda/std/array>
#include <cuda/std/bit>
#include <cuda/stream>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace pyro::setup {
    inline float3 vector3(std::array<float, 3> v) { return {v[0], v[1], v[2]}; }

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

    void select_step(const SimulationConfig& config, const auto& launch) {
        const auto& domain   = config.domain;
        const auto& geometry = domain.geometry;
        const auto& velocity = config.velocity;
        const auto choose    = [&]<typename Advance> {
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
            launch.template operator()<Advance>(conditions);
            return true;
        };
        if (!match(std::type_identity<compiled::Steps>{}, choose)) throw std::runtime_error("No compiled step for this domain, velocity, integration and pressure operator");
    }

    template <Shape shape, Falloff falloff>
    auto region(const Geometry& g, double time) {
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
    void initialize(F& dst, const InitialConfig& initial, const std::vector<Geometry>& geometry, cuda::stream_ref stream) {
        const auto value = [&]<std::size_t... i>(std::index_sequence<i...>) { return typename F::Value{initial.value[i]...}; }(std::make_index_sequence<field_channels<F>>{});
        if (!initial.geometry || initial.value == std::array<float, 4>{}) {
            dst.fill(value, stream);
            return;
        }

        static constexpr std::array shapes{Shape::Sphere, Shape::Box, Shape::CylinderX, Shape::CylinderY, Shape::CylinderZ};
        static constexpr std::array falloffs{Falloff::Hard, Falloff::Linear, Falloff::Smoothstep};
        const auto& g = geometry[*initial.geometry];
        select(
            shapes, g.shape,
            [&]<std::size_t i> {
                select(
                    falloffs, g.falloff,
                    [&]<std::size_t j> {
                        const auto mask = region<shapes[i], falloffs[j]>(g, 0.);
                        dst.generate(RegionalValue{value, mask}, stream);
                    },
                    "initial falloff");
            },
            "initial shape");
    }

    template <typename Advance>
    void bind_pressure(Advance& step, const PressureConfig& cfg, auto& coefficients) {
        auto& pressure   = step.pressure;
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
                        const auto stream = step.execution.stream;
                        auto& beta        = coefficients.emplace(stream, step.execution.pool);
                        const auto& data  = std::get<FaceCoefficients>(cfg.coefficient);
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

    template <typename Advance>
    void bind_velocity(Advance& step, const VelocityConfig& v, const DomainConfig& domain) {
        auto& velocity            = step.velocity;
        const auto sample         = [&domain](double t) { return BoundaryValues<float3>::generate([&](int i) { return vector3(domain.boundaries[i].velocity.at(t)); }); };
        velocity.exterior.current = sample(0.);
        velocity.exterior.next    = velocity.exterior.current;
        if (std::any_of(domain.boundaries.begin(), domain.boundaries.end(), [](const auto& face) { return !face.velocity.keys.empty(); })) velocity.sample_exterior = sample;
        const bool independent = v.face_prediction == FacePrediction::Independent;
        if (const auto* characteristic = std::get_if<CharacteristicConfig>(&v.transport)) {
            select(
                compiled::Velocity<Advance>::characteristic, *characteristic,
                [&]<std::size_t i> {
                    static constexpr auto t = compiled::Velocity<Advance>::characteristic[i];
                    static_assert(!t.texture);
                    static constexpr bool reuse = t.method == AdvectionMethod::BFECC && std::same_as<typename Advance::Faces::Format, FP32>;
                    velocity.template use_advection<Advection<t.method, t.filter, t.limiter, 2>, Trajectory<typename Advance::Domain, t.trace, t.segments>, t.velocity_filter, reuse>();
                    if constexpr (!Advance::mac)
                        if (independent) velocity.template use_face_advection<Advection<t.method, t.filter, t.limiter, 2>, Trajectory<typename Advance::Domain, t.trace, t.segments>, t.velocity_filter, reuse>();
                },
                "velocity transport");
        } else {
            select(
                compiled::Velocity<Advance>::momentum, std::get<MomentumConfig>(v.transport),
                [&]<std::size_t i> {
                    static constexpr auto t = compiled::Velocity<Advance>::momentum[i];
                    using Op                = Momentum<t.reconstruction, t.form, t.slope, FluxStorage::Recomputed>;
                    velocity.template use_momentum<Op>();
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

    template <typename Advance>
    void bind_forces(Advance& step, const SimulationConfig& config, const auto& fields) {
        auto& forces    = step.forces;
        const auto curl = [&config](double t) {
            const auto& c = *config.confinement;
            return Confinement<VorticityStorage::Cached>{c.strength.at(t), c.epsilon, c.length};
        };
        const bool together = config.confinement && config.buoyancy && config.confinement->phase == config.buoyancy->phase;
        if (config.buoyancy) {
            const auto& b = *config.buoyancy;
            select(
                compiled::Forces<Advance>::buoyancy, b.spec,
                [&]<std::size_t i> {
                    static constexpr auto spec = compiled::Forces<Advance>::buoyancy[i];
                    const auto lift            = [&b](double t) {
                        Buoyancy<spec.mode, spec.direction> value{b.heat_lift.at(t), b.smoke_weight.at(t)};
                        if constexpr (spec.direction == ForceDirection::Vector) value.up = vector3(b.up.at(t));
                        return value;
                    };
                    const auto attach = [&]<typename... Slots>(const Slots&... input) {
                        if constexpr (((Slots::Field::location == Location::Cell && field_channels<typename Slots::Field> == 1) && ...)) {
                            const auto buoyancy = forces.buoyancy(lift, input...);
                            if (together) forces.add(b.phase == Phase::Final, buoyancy, curl);
                            else forces.add(b.phase == Phase::Final, buoyancy);
                        } else throw std::runtime_error("Buoyancy requires cell scalars");
                    };
                    if constexpr (spec.mode == BuoyancyMode::Combined) std::visit(attach, fields[b.smoke], fields[b.temperature]);
                    else std::visit(attach, fields[spec.mode == BuoyancyMode::Smoke ? b.smoke : b.temperature]);
                },
                "buoyancy");
        }
        if (config.confinement && !together) forces.add(config.confinement->phase == Phase::Final, curl);
        for (const auto& drive : config.drives) {
            const auto& g = config.geometry[drive.geometry];
            select(
                compiled::Forces<Advance>::drives, compiled::Drive{g.shape, g.falloff, drive.mode},
                [&]<std::size_t i> {
                    constexpr auto spec = compiled::Forces<Advance>::drives[i];
                    auto mask           = region<spec.shape, spec.falloff>(g, 0.);
                    if (drive.phase != Phase::Final && spec.mode == VelocityMode::Set) throw std::runtime_error("Set velocity requires final phase");
                    const bool animated = !drive.value.keys.empty() || !drive.rate.keys.empty() || !g.center.keys.empty() || !g.radii.keys.empty() || !g.width.keys.empty();
                    const VelocitySource<spec.mode, float3, decltype(mask)> initial{vector3(drive.value.at(0.)), mask, drive.rate.at(0.)};
                    forces.template add_drive<spec.mode>(drive.phase == Phase::Final, [&drive, &g, initial, animated](double t) {
                        if (!animated) return initial;
                        auto term        = initial;
                        constexpr auto s = compiled::Forces<Advance>::drives[i];
                        term.value       = vector3(drive.value.at(t));
                        term.mask        = region<s.shape, s.falloff>(g, t);
                        term.rate        = drive.rate.at(t);
                        return term;
                    });
                },
                "velocity drive");
        }
    }

    template <typename Advance, typename Slots>
    void bind_diffusion(Advance& step, Slots& field, unsigned id, const DiffusionConfig& cfg, bool adaptive) {
        select_diffusion<compiled::Transport<Advance, Slots>::diffusion>(
            cfg,
            [&]<typename Op, std::size_t i>(auto budget) {
                constexpr auto d      = compiled::Transport<Advance, Slots>::diffusion[i];
                const auto values     = [&cfg](double t) { return BoundaryValues<float>::generate([&](int i) { return cfg.values[i].at(t); }); };
                const auto initial    = values(0.);
                const auto conditions = BoundaryConditions::generate([&](int i) { return FaceCondition{cfg.condition[i], cfg.a[i], cfg.b[i]}; });
                const bool animated   = std::any_of(cfg.values.begin(), cfg.values.end(), [](const auto& v) { return !v.keys.empty(); });
                const auto source     = [&cfg, initial, conditions, values, animated](StepTime time) { return Op{cfg.coefficient.at(time.start), {conditions, animated ? values(time.start) : initial, animated ? values(time.at(1.f)) : initial}}; };
                if constexpr (!d.splitting) step.fields.add_stage_source(field, [source](StepTime time, float) { return source(time); });
                else step.fields.template use_diffusion<*d.splitting>(id, field, source, budget);
                if constexpr (!Op::implicit)
                    if (adaptive) {
                        auto& rates = d.splitting ? step.fields.split_rates : step.fields.stage_rates;
                        rates.emplace_back([source](double t) { return source({t, 0.f}).template explicit_rate<typename Slots::Field>(); });
                    }
            },
            "field diffusion");
    }

    template <typename Advance, typename Slots>
    void bind_sources(Advance& step, Slots& field, unsigned id, const SimulationConfig& config) {
        const auto& cfg = config.fields[id];
        if (!Slots::stage_coupled && cfg.half_life && cfg.decay_phase == Phase::Stage) throw std::runtime_error("Stage dissipation requires coupled flux");
        const auto count       = std::count_if(config.emitters.begin(), config.emitters.end(), [&](const auto& e) { return e.field == id && e.phase == Phase::After; });
        const bool decay_after = field.decay && cfg.decay_phase != Phase::Stage;
        const auto decay       = [&field](StepTime) { return *field.decay; };
        if (decay_after && count != 1 && config.time.decay_first) step.fields.add_update(field, decay);
        for (const auto& source : config.emitters) {
            if (source.field != id) continue;
            const auto& g = config.geometry[source.geometry];
            select(
                compiled::Transport<Advance, Slots>::sources, compiled::Source{g.shape, g.falloff, source.mode},
                [&]<std::size_t i> {
                    constexpr auto spec = compiled::Transport<Advance, Slots>::sources[i];
                    auto mask           = region<spec.shape, spec.falloff>(g, 0.);
                    const ScalarSource<spec.mode, decltype(mask), float> initial{mask, source.value.at(0.), source.rate.at(0.)};
                    const bool animated = !source.value.keys.empty() || !source.rate.keys.empty() || !g.center.keys.empty() || !g.radii.keys.empty() || !g.width.keys.empty();
                    const auto term     = [&g, &source, initial, animated](double t) {
                        if (!animated) return initial;
                        constexpr auto s = compiled::Transport<Advance, Slots>::sources[i];
                        auto value       = initial;
                        value.mask       = region<s.shape, s.falloff>(g, t);
                        value.value      = source.value.at(t);
                        value.rate       = source.rate.at(t);
                        return value;
                    };
                    if (source.phase == Phase::Stage) {
                        if constexpr (Slots::stage_coupled && (spec.mode == SourceMode::Add || spec.mode == SourceMode::Relax || spec.mode == SourceMode::Multiply)) step.fields.add_stage_source(field, [term](StepTime time, float input) { return term(time.at(input)); });
                        else throw std::runtime_error("Stage source requires coupled flux and a rate");
                        return;
                    }
                    const auto emit = [term](StepTime time) { return term(time.at(1.f)); };
                    if (decay_after && count == 1) {
                        if (config.time.decay_first) step.fields.add_update(field, decay, emit);
                        else step.fields.add_update(field, emit, decay);
                    } else step.fields.add_update(field, emit);
                },
                cfg.name + " source");
        }
        if (decay_after && count != 1 && !config.time.decay_first) step.fields.add_update(field, decay);
    }

    template <std::size_t i, typename Advance, typename Slots>
    void bind_advection(Advance& step, Slots& field) {
        static constexpr auto t     = compiled::Transport<Advance, Slots>::characteristic[i];
        using Op                    = Advection<t.method, t.filter, t.limiter, 2>;
        static constexpr bool reuse = t.method == AdvectionMethod::BFECC && detail::LinearPrediction<typename Slots::Field>;
        if constexpr (t.texture) {
            const auto desc   = TextureSampler<typename Slots::Field>::descriptor();
            const auto first  = field.textures[0].emplace((field.half ? *field.half : field[0]).storage.array, desc).texture;
            const auto second = field.half ? first : field.textures[1].emplace(field[1].storage.array, desc).texture;
            const std::array textures{first, second};
            step.fields.template use_advection<Op, Trajectory<typename Advance::Domain, t.trace, t.segments>, t.velocity_filter, t.carrier, reuse>(field, field.exterior, textures);
        } else step.fields.template use_advection<Op, Trajectory<typename Advance::Domain, t.trace, t.segments>, t.velocity_filter, t.carrier, reuse>(field, field.exterior);
    }

    template <typename Advance, typename Slots>
    void bind_field(Advance& step, Slots& field, unsigned id, const SimulationConfig& config) {
        const auto& cfg   = config.fields[id];
        const auto sample = [&cfg](double time) {
            using F = typename Slots::Field;
            return BoundaryValues<typename F::Value>::generate([&](int i) -> typename F::Value {
                const auto q = cfg.exterior[i].at(time);
                if constexpr (field_channels<F> == 1) return q[0];
                else if constexpr (field_channels<F> == 2) return {q[0], q[1]};
                else return {q[0], q[1], q[2], q[3]};
            });
        };
        field.exterior.current = sample(0.);
        field.exterior.next    = field.exterior.current;
        if (cfg.half_life) field.decay = Dissipation::half_life(cfg.half_life->at(0.));
        const bool exterior = std::any_of(cfg.exterior.begin(), cfg.exterior.end(), [](const auto& e) { return !e.keys.empty(); });
        const bool decay    = cfg.half_life && !cfg.half_life->keys.empty();
        if (exterior) {
            if constexpr (Slots::stage_coupled) step.fields.stage_samples.emplace_back([&field, sample](double t) { field.exterior.current = sample(t); });
            else step.fields.samples.emplace_back([&field, sample](StepTime time) { field.exterior = {sample(time.start), sample(time.at(1.f))}; });
        }
        if (decay) {
            if (cfg.decay_phase == Phase::Stage) step.fields.stage_samples.emplace_back([&field, &cfg](double t) { field.decay = Dissipation::half_life(cfg.half_life->at(t)); });
            else step.fields.samples.emplace_back([&field, &cfg](StepTime time) { field.decay = Dissipation::half_life(cfg.half_life->at(time.at(1.f))); });
        }

        if (cfg.diffusion) bind_diffusion(step, field, id, *cfg.diffusion, std::holds_alternative<AdaptiveStep>(config.time.step));

        if (const auto* trace = std::get_if<CharacteristicConfig>(&cfg.transport)) {
            select(compiled::Transport<Advance, Slots>::characteristic, *trace, [&]<std::size_t i> { bind_advection<i>(step, field); }, cfg.name + " transport");
        } else {
            select(
                compiled::Transport<Advance, Slots>::flux, std::get<FluxConfig>(cfg.transport),
                [&]<std::size_t i> {
                    constexpr auto t = compiled::Transport<Advance, Slots>::flux[i];
                    using Op         = Flux<t.scheme.reconstruction, t.scheme.slope, FluxStorage::Recomputed, t.limit, t.scheme.form>;
                    if constexpr (Slots::stage_coupled) {
                        if (field.decay && cfg.decay_phase == Phase::Stage) step.fields.template use_coupled<Op>(field, field.exterior.current, *field.decay);
                        else step.fields.template use_coupled<Op>(field, field.exterior.current);
                    } else step.fields.template use_flux<Op, t.integration, t.carrier>(field, field.exterior);
                },
                cfg.name + " flux");
        }
        if constexpr (Slots::Field::location == Location::Cell && field_channels<typename Slots::Field> == 1) bind_sources(step, field, id, config);
        else if (cfg.half_life || std::any_of(config.emitters.begin(), config.emitters.end(), [id](const auto& e) { return e.field == id; })) throw std::runtime_error("Updates require cell scalars");
    }

    template <typename Advance>
    void bind_fields(Advance& step, const SimulationConfig& config, auto& fields) {
        for (unsigned id = 0; id < config.fields.size(); ++id) {
            const auto& cfg   = config.fields[id];
            const auto* trace = std::get_if<CharacteristicConfig>(&cfg.transport);
            const auto* flux  = std::get_if<FluxConfig>(&cfg.transport);
            const bool found  = match(std::type_identity<typename compiled::Fields<Advance>::Storage>{}, [&]<typename Slots> {
                if (cfg.site != Slots::Field::location || cfg.storage != Slots::Field::layout || cfg.precision != precision<typename Slots::Field> || cfg.channels != field_channels<typename Slots::Field>) return false;
                if ((flux && flux->coupled) != Slots::stage_coupled) return false;
                const auto supports = [](const auto& methods, const auto& value) { return std::find(methods.begin(), methods.end(), value) != methods.end(); };
                if (trace && !supports(compiled::Transport<Advance, Slots>::characteristic, *trace)) return false;
                if (flux && !supports(compiled::Transport<Advance, Slots>::flux, *flux)) return false;
                if (cfg.diffusion && !supports(compiled::Transport<Advance, Slots>::diffusion, cfg.diffusion->scheme)) return false;
                auto& field = std::get<Slots>(fields.emplace_back(std::in_place_type<Slots>, Advance::multi, step.execution.stream, step.execution.pool));
                initialize(field[step.state.current], cfg.initial, config.geometry, step.execution.stream);
                bind_field(step, field, id, config);
                return true;
            });
            if (!found) throw std::runtime_error("No compiled field configuration for " + cfg.name);
        }
    }
}
#endif
