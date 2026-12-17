#include "../fluid/buoyancy.cuh"
#include "../fluid/confinement.cuh"
#include "../fluid/diffusion.cuh"
#include "../fluid/momentum.cuh"
#include "../fluid/step.cuh"
#include "../fluid/time_step.cuh"
#include "simulation.cuh"
#include "specializations.cuh"
#include <cstring>
#include <deque>
#include <limits>
#include <memory>
#include <variant>

namespace pyro {
    namespace {
        float3 vector3(std::array<float, 3> v) { return {v[0], v[1], v[2]}; }

        auto six_faces(const auto& face) { return BoundaryValues<decltype(face(0))>{face(0), face(1), face(2), face(3), face(4), face(5)}; }

        template <typename Spec, std::size_t n>
        void select(const std::array<Spec, n>& specs, const auto& value, const auto& bind, const std::string& name) {
            const bool found = [&]<std::size_t... i>(std::index_sequence<i...>) { return ((specs[i] == value && (bind.template operator()<i>(), true)) || ...); }(std::make_index_sequence<n>{});
            if (!found) throw std::runtime_error("No compiled configuration for " + name);
        }

        template <typename F>
        constexpr int channels = sizeof(typename F::Value) / sizeof(float);

        template <typename F>
        constexpr Precision precision = sizeof(typename F::Format::Element) == sizeof(typename F::Value) ? Precision::Single : Precision::Half;

        template <typename Choices>
        bool match_type(const auto& bind) {
            return [&]<std::size_t... i>(std::index_sequence<i...>) { return (bind.template operator()<std::tuple_element_t<i, Choices>>() || ...); }(std::make_index_sequence<std::tuple_size_v<Choices>>{});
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
                    } else bind.template operator()<Diffusion<DiffusionMethod::Explicit, void>, i>(nullptr);
                },
                name);
        }

        struct AnalyticRegion {
            float3 center, radii;
            float width;

            template <Shape shape, Falloff profile>
            __host__ __device__ auto make() const {
                if constexpr (shape == Shape::Sphere) return Sphere<profile>{center, radii.x, width};
                else if constexpr (shape == Shape::Box) return Box<profile>{center, radii, width};
                else if constexpr (shape == Shape::CylinderX) return Cylinder<profile, Axis::X>{center, radii.y, radii.x, width};
                else if constexpr (shape == Shape::CylinderY) return Cylinder<profile, Axis::Y>{center, radii.x, radii.y, width};
                else if constexpr (shape == Shape::CylinderZ) return Cylinder<profile, Axis::Z>{center, radii.x, radii.z, width};
            }

            template <Falloff profile>
            __device__ float evaluate(Shape shape, float3 point) const {
                if (shape == Shape::Sphere) return make<Shape::Sphere, profile>()(point);
                if (shape == Shape::Box) return make<Shape::Box, profile>()(point);
                if (shape == Shape::CylinderX) return make<Shape::CylinderX, profile>()(point);
                if (shape == Shape::CylinderY) return make<Shape::CylinderY, profile>()(point);
                return make<Shape::CylinderZ, profile>()(point);
            }
        };

        struct InitialData {
            float4 value;
            const float* samples;
            int stride, offset;
            Shape shape;
            Falloff falloff;
            AnalyticRegion region;
            const float* mask;

            template <typename Write>
            __device__ static void run(int3 p, Write dst, InitialData data) {
                constexpr auto n = Write::Lattice::active_box.extent;
                const int index  = (p.z * n.y + p.y) * n.x + p.x;
                float scale      = 1.f;
                if (data.shape == Shape::Mask) {
                    scale = detail::source_value<typename Write::Lattice>(typename Field<typename Write::Lattice::Domain, FP32, Location::Cell, Storage::Linear, NoGhost>::ReadView{{data.mask}}, p);
                } else if (data.shape != Shape::Uniform) {
                    const auto pos = Write::Lattice::Domain::template index_to_world<Write::Lattice::location>(p);
                    if (data.falloff == Falloff::Hard) scale = data.region.evaluate<Falloff::Hard>(data.shape, pos);
                    else if (data.falloff == Falloff::Linear) scale = data.region.evaluate<Falloff::Linear>(data.shape, pos);
                    else scale = data.region.evaluate<Falloff::Smoothstep>(data.shape, pos);
                }
                const auto load = [&](int i, float v) { return scale * (data.samples ? data.samples[data.offset + data.stride * index + i] : v); };
                const auto a    = data.value;
                if constexpr (std::same_as<typename Write::FieldType::Value, float>) dst.store(p, load(0, a.x));
                else if constexpr (std::same_as<typename Write::FieldType::Value, float2>) dst.store(p, {load(0, a.x), load(1, a.y)});
                else if constexpr (std::same_as<typename Write::FieldType::Value, float3>) dst.store(p, {load(0, a.x), load(1, a.y), load(2, a.z)});
                else dst.store(p, {load(0, a.x), load(1, a.y), load(2, a.z), load(3, a.w)});
            }
        };

        struct CopyField {
            template <typename Read, typename Write>
            __device__ static void run(int3 p, Read src, Write dst) {
                dst.store(p, src.load(p));
            }
        };

        template <typename Slots>
        struct FieldState {
            typename Slots::Field storage[2];
            Slots fields;
            AdvectionValues<typename Slots::Field::Value> exterior{};
            std::optional<Dissipation> decay;
            std::array<std::optional<Texture>, 2> textures;

            FieldState(bool multi, cuda::stream_ref stream, cuda::device_memory_pool& pool)
                : storage{{stream, pool}, {stream, pool}},
                  fields(storage, multi, stream, pool) {}
        };

        struct Timeline {
            const AdaptiveStep* limits;
            const Track<float>& step_size;
            double time{};
            float dt{};
            std::vector<std::function<void(double)>> starts, stages, ends;
            std::vector<std::function<void(double, double)>> intervals;
            std::vector<std::function<float()>> split_rates, stage_rates;
            std::function<float(StepLimits, double)> adaptive;

            explicit Timeline(const TimeConfig& config)
                : limits(std::get_if<AdaptiveStep>(&config.step)),
                  step_size(limits ? limits->max_dt : std::get<Track<float>>(config.step)) {}

            void animate(Phase phase, auto action, const auto&... inputs) {
                action(0.);
                if ((!inputs.keys.empty() || ...)) (phase == Phase::Stage ? stages : ends).emplace_back(std::move(action));
            }

            void begin(double remaining) {
                for (const auto& update : starts) update(time);
                dt = step_size.at(time);
                if (limits) {
                    StepLimits rates{dt, limits->displacement, limits->outflow};
                    for (const auto& rate : split_rates) rates.split_rate = std::max(rates.split_rate, rate());
                    for (const auto& rate : stage_rates) rates.stage_rate = std::max(rates.stage_rate, rate());
                    dt = adaptive(rates, remaining);
                } else dt = StepLimits::fixed(dt, remaining);
                for (const auto& update : intervals) update(time, time + dt);
                for (const auto& update : ends) update(time + dt);
            }
        };

        struct SimulationProfile {
            Timing<StepPhase> timing;
            std::array<unsigned, unsigned(StepPhase::Count)> rows{};

            SimulationProfile(cuda::stream_ref stream, auto& step, const SimulationConfig& cfg, Metrics& metrics)
                : timing(stream, 1 + 3 * int(cfg.fields.size()) + 10 * Stage::count(cfg.time.integration)) {
                auto& labels   = metrics.labels;
                const auto add = [&](const std::string& name, auto... phases) {
                    ((rows[unsigned(phases)] = unsigned(labels.size())), ...);
                    labels.push_back(name);
                };
                add("Simulation", StepPhase::Total);
                add("Velocity", StepPhase::Predict);
                const auto bound = step.bind_timing(timing);
                if (bound[unsigned(StepPhase::Forces)] || bound[unsigned(StepPhase::FinalForces)]) add("Forces", StepPhase::Forces, StepPhase::FinalForces);
                if (bound[unsigned(StepPhase::Viscosity)]) add("Viscosity", StepPhase::Viscosity);
                add("Pressure", StepPhase::Solve);
                add("Projection", StepPhase::Faces, StepPhase::Rhs, StepPhase::Correct);
                if (bound[unsigned(StepPhase::Coupled)]) add("Coupled", StepPhase::Coupled);
                if (bound[unsigned(StepPhase::DiffusePost)]) add("Diffusion", StepPhase::DiffusePre, StepPhase::DiffusePost);
                rows[unsigned(StepPhase::Map)] = unsigned(labels.size());
                for (unsigned i = 0; i < bound[unsigned(StepPhase::Map)]; ++i) labels.push_back("Map " + std::to_string(i));
                rows[unsigned(StepPhase::Field)] = unsigned(labels.size());
                for (const auto& f : cfg.fields) {
                    const auto* flux = std::get_if<FluxConfig>(&f.transport);
                    if (!flux || !flux->coupled) labels.push_back(f.name);
                }
                if (bound[unsigned(StepPhase::Updates)]) add("Sources", StepPhase::Updates);
                metrics.ms.resize(labels.size());
            }

            void collect(Metrics& metrics) {
                timing.collect(false);
                std::fill(metrics.ms.begin(), metrics.ms.end(), 0.f);
                for (const auto& row : timing.records) metrics.ms[rows[unsigned(row.label)] + row.index] += row.ms;
            }
        };

        template <typename Advance>
        struct SimulationState {
            static constexpr bool multi = Advance::multi;
            static constexpr bool mac   = Advance::mac;
            using Cell                  = Field<typename Advance::Domain, FP32, Location::Cell, Storage::Linear, NoGhost>;
            using Cells                 = std::conditional_t<mac, VectorField<typename Advance::Domain, FP32, VectorLayout::Cell, Storage::Linear, NoGhost>, typename Advance::Velocity>;

            template <typename... Slots>
            static auto field_types(std::tuple<Slots...>*) -> std::variant<FieldState<Slots>...>;

            const SimulationConfig& config;
            cuda::device_memory_pool pool{cuda::device_ref{0}};
            cuda::stream stream{cuda::device_ref{0}};
            typename Advance::StateType state{stream, pool};
            std::deque<decltype(field_types(static_cast<typename compiled::Fields<Advance>::Types*>(nullptr)))> fields;
            std::optional<Cell> expansion, inverse;
            std::optional<typename Advance::Faces> coefficients;
            std::optional<Confinement<VorticityStorage::Cached>> confinement;
            std::vector<std::unique_ptr<void, void (*)(void*)>> resources;
            std::vector<std::optional<Cell>> masks;
            std::optional<SimulationProfile> profile;
            Timeline timeline{config.time};
            BoundaryValues<float> values{};
            AdvectionValues<float3> exterior{};
            decltype(cuda::make_pinned_buffer<ExecutionStatus>(stream, 1, cuda::no_init)) readback = cuda::make_pinned_buffer<ExecutionStatus>(stream, 1, cuda::no_init);
            Advance step;
            Simulation simulation{stream.get(), {}, config.domain.geometry, config.velocity.layout, config.time.stop};

            template <typename T, typename... Args>
            T& hold(Args&&... args) {
                std::unique_ptr<void, void (*)(void*)> item(new T(std::forward<Args>(args)...), [](void* p) { delete static_cast<T*>(p); });
                return *static_cast<T*>(resources.emplace_back(std::move(item)).get());
            }

            template <typename F, typename Data>
            void initialize(F& dst, const Data& data) {
                constexpr bool split = std::is_void_v<typename F::WriteView::Lattice>;
                InitialData init{.stride = split ? 1 : channels<F>, .shape = Shape::Uniform};
                const std::vector<float>* samples = nullptr;
                if constexpr (std::same_as<Data, InitialConfig>) {
                    samples           = std::get_if<std::vector<float>>(&data);
                    const auto* value = std::get_if<std::array<float, 4>>(&data);
                    if (const auto* masked = std::get_if<GeometricInitial>(&data)) {
                        value         = &masked->value;
                        const auto& g = config.geometry[masked->geometry];
                        init.shape    = g.shape;
                        init.falloff  = g.falloff;
                        if (g.shape == Shape::Mask) init.mask = masks[masked->geometry]->read_view().memory.data;
                        else init.region = {vector3(g.center.at(0)), vector3(g.radii.at(0)), g.width.at(0)};
                    }
                    if (value) std::memcpy(&init.value, value->data(), sizeof(init.value));
                } else if constexpr (std::same_as<Data, float>) init.value.x = data;
                else samples = &data;

                cuda::buffer<float, cuda::mr::device_accessible> buffer(stream, pool.as_ref());
                if (samples) {
                    constexpr auto count = [] {
                        if constexpr (split) return F::X::active_box.size() + F::Y::active_box.size() + F::Z::active_box.size();
                        else return F::WriteView::Lattice::active_box.size() * channels<F>;
                    }();
                    if (samples->size() != count) throw std::runtime_error("Incorrect field sample count");
                    buffer      = cuda::make_buffer<float>(stream, pool.as_ref(), count, cuda::no_init);
                    auto status = cudaMemcpyAsync(buffer.data(), samples->data(), sizeof(float) * count, cudaMemcpyHostToDevice, stream.get());
                    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
                    init.samples = buffer.data();
                }
                if constexpr (split) {
                    ControlVolume<typename F::X>::template launch<InitialData>(stream, dst.x.write_view(), init);
                    init.offset += int(F::X::active_box.size());
                    init.value.x = init.value.y;
                    ControlVolume<typename F::Y>::template launch<InitialData>(stream, dst.y.write_view(), init);
                    init.offset += int(F::Y::active_box.size());
                    init.value.x = init.value.z;
                    ControlVolume<typename F::Z>::template launch<InitialData>(stream, dst.z.write_view(), init);
                } else ControlVolume<typename F::WriteView::Lattice>::template launch<InitialData>(stream, dst.write_view(), init);
            }

            template <Shape shape, Falloff falloff>
            auto region(unsigned id, double time) {
                if constexpr (shape == Shape::Mask) return masks[id]->read_view();
                else {
                    const auto& g = config.geometry[id];
                    return AnalyticRegion{vector3(g.center.at(time)), vector3(g.radii.at(time)), g.width.at(time)}.make<shape, falloff>();
                }
            }

            void bind_pressure() {
                const auto& cfg = config.pressure;
                const auto& bc  = step.pressure.projection.boundary.pressure;
                select(
                    compiled::Pressure<typename Advance::PressureType::Operator>::solvers, cfg.scheme,
                    [&]<std::size_t i> {
                        static constexpr auto p = compiled::Pressure<typename Advance::PressureType::Operator>::solvers[i];
                        using Real              = std::conditional_t<p.reduction == Precision::Double, double, float>;
                        const auto budget       = [&] {
                            if constexpr (Advance::fixed) return FixedBudget{cfg.iterations, cfg.restart};
                            else {
                                const auto& t = *cfg.tolerance;
                                return Tolerance<Real>{Real(t.absolute), Real(t.relative), cfg.iterations, t.interval, cfg.restart};
                            }
                        }();
                        using Solver = Krylov<typename Advance::Domain, Real, 256, 4096, Location::Cell>;
                        if constexpr (p.multigrid.has_value()) {
                            static constexpr auto h = *p.multigrid;
                            using MG                = Multigrid<typename Advance::Domain, h.levels, h.interpolation, h.smoother, std::conditional_t<std::same_as<typename Advance::PressureType::Operator::Beta, float>, float, void>, std::conditional_t<h.reduction == Precision::Double, double, float>, ColorMapping::CompactX>;
                            typename MG::Smoothing smoothing{cfg.sweeps, cfg.coarse_steps, h.smoother == RelaxationMethod::RedBlackGaussSeidel ? 1.f : cfg.omega};
                            auto& mg = [&]() -> MG& {
                                if constexpr (std::same_as<typename Advance::PressureType::Operator::Beta, float>) return hold<MG>(bc, std::get<float>(cfg.coefficient), smoothing);
                                else return hold<MG>(bc, smoothing);
                            }();
                            if constexpr (p.method == LinearMethod::MGPCG) step.template bind_krylov<p.method, Solver, MultigridProjection::Fused>(mg, budget, nullptr, cfg.guess, cfg.initial_projection);
                            else step.bind_multigrid(mg, budget, cfg.guess, cfg.initial_projection);
                        } else {
                            const auto matrix = [&] {
                                if constexpr (std::same_as<typename Advance::PressureType::Operator::Beta, float>) return typename Advance::PressureType::Operator(bc, std::get<float>(cfg.coefficient));
                                else if constexpr (Advance::PressureType::Operator::constant_coefficient) return typename Advance::PressureType::Operator(bc);
                                else {
                                    auto& beta       = coefficients.emplace(stream, pool);
                                    const auto& data = std::get<FaceCoefficients>(cfg.coefficient);
                                    initialize(beta.x, data[0]);
                                    initialize(beta.y, data[1]);
                                    initialize(beta.z, data[2]);
                                    return typename Advance::PressureType::Operator(bc, beta.read_view());
                                }
                            }();
                            if constexpr (p.method == LinearMethod::CachedDiagonalPCG) {
                                inverse.emplace(stream, pool);
                                matrix.inverse_diagonal(inverse->write_view(), stream);
                                step.template bind_krylov<p.method, Solver>(matrix, budget, inverse->read_view(), cfg.guess, cfg.initial_projection);
                            } else step.template bind_krylov<p.method, Solver>(matrix, budget, nullptr, cfg.guess, cfg.initial_projection);
                        }
                    },
                    "pressure solver");
                if (cfg.initial_projection.value_or(cfg.guess) == InitialGuess::Existing) initialize(step.pressure.phi, cfg.potential);
            }

            void bind_velocity(const FlowConditions& conditions) {
                const auto& v          = config.velocity;
                const bool independent = v.prediction == Prediction::Independent;
                if (const auto* characteristic = std::get_if<CharacteristicConfig>(&v.transport)) {
                    select(
                        compiled::Velocity<Advance>::characteristic, *characteristic,
                        [&]<std::size_t i> {
                            static constexpr auto t = compiled::Velocity<Advance>::characteristic[i];
                            static_assert(!t.texture);
                            static constexpr bool reuse = t.method == AdvectionMethod::BFECC && std::same_as<typename Advance::Faces::Format, FP32>;
                            step.template bind_velocity<Advection<t.method, t.filter, t.limiter, 2>, Trajectory<typename Advance::Domain, t.trace, t.segments>, t.velocity_filter, reuse>(exterior);
                            if constexpr (!mac)
                                if (independent) step.template bind_face_prediction<Advection<t.method, t.filter, t.limiter, 2>, Trajectory<typename Advance::Domain, t.trace, t.segments>, t.velocity_filter, reuse>(exterior);
                        },
                        "velocity transport");
                } else {
                    select(
                        compiled::Velocity<Advance>::momentum, std::get<MomentumConfig>(v.transport),
                        [&]<std::size_t i> {
                            static constexpr auto t = compiled::Velocity<Advance>::momentum[i];
                            using Op                = Momentum<t.reconstruction, t.form, t.slope, FluxStorage::Recomputed>;
                            step.template bind_momentum<Op>(exterior.current, nullptr, nullptr);
                        },
                        "momentum transport");
                }
                if (!v.viscosity) return;
                const auto& visc = *v.viscosity;
                select_diffusion<compiled::Velocity<Advance>::viscosity>(
                    visc,
                    [&]<typename Op, std::size_t i>(auto budget) {
                        static constexpr auto d = compiled::Velocity<Advance>::viscosity[i];
                        auto& op                = hold<Viscosity<Op>>(visc.coefficient.at(0), conditions, values, values);
                        if (!visc.coefficient.keys.empty())
                            timeline.starts.emplace_back([&op, &visc](double time) {
                                const float value = visc.coefficient.at(time);
                                for (auto& component : op.components) component.coefficient = value;
                            });
                        if (step.boundary_at) timeline.intervals.emplace_back([this, &op, conditions](double start, double end) { op = Viscosity<Op>(op.components[0].coefficient, conditions, boundary(start), boundary(end)); });
                        if constexpr (!d.splitting) step.add_stage_viscosity(op);
                        else step.bind_viscosity(op, *d.splitting, budget);
                        if constexpr (!Op::implicit)
                            if (timeline.limits)
                                (!d.splitting ? timeline.stage_rates : timeline.split_rates).emplace_back([&op, independent] {
                                    const auto rate = [&]<typename V>() {
                                        if constexpr (V::is_packed) return std::max({op.components[0].template explicit_rate<typename V::Packed>(), op.components[1].template explicit_rate<typename V::Packed>(), op.components[2].template explicit_rate<typename V::Packed>()});
                                        else return std::max({op.components[0].template explicit_rate<typename V::X>(), op.components[1].template explicit_rate<typename V::Y>(), op.components[2].template explicit_rate<typename V::Z>()});
                                    };
                                    if (!mac && independent) return std::max(rate.template operator()<typename Advance::Velocity>(), rate.template operator()<typename Advance::Faces>());
                                    else return rate.template operator()<typename Advance::Velocity>();
                                });
                    },
                    "viscosity");
            }

            void bind_forces() {
                const auto bind = [&](Phase phase, auto&... terms) {
                    if (phase == Phase::Stage) step.add_force(terms...);
                    else step.add_final_force(terms...);
                };
                Confinement<VorticityStorage::Cached>* curl = nullptr;
                if (config.confinement) {
                    const auto& c = *config.confinement;
                    curl          = &confinement.emplace(c.strength.at(0), c.epsilon, c.length);
                    timeline.animate(c.phase, [curl, &c](double t) { curl->strength = c.strength.at(t); }, c.strength);
                }
                if (config.buoyancy) {
                    const auto& b = *config.buoyancy;
                    select(
                        compiled::Velocity<Advance>::buoyancy, b.spec,
                        [&]<std::size_t i> {
                            static constexpr auto spec = compiled::Velocity<Advance>::buoyancy[i];
                            auto& lift                 = hold<Buoyancy<spec.mode, spec.direction>>();
                            timeline.animate(
                                b.phase,
                                [&lift, &b](double t) {
                                    lift.heat_lift    = b.heat_lift.at(t);
                                    lift.smoke_weight = b.smoke_weight.at(t);
                                    if constexpr (compiled::Velocity<Advance>::buoyancy[i].direction == ForceDirection::Vector) lift.up = vector3(b.up.at(t));
                                },
                                b.heat_lift, b.smoke_weight, b.up);
                            const auto attach = [&]<typename... Slots>(FieldState<Slots>&... input) {
                                if constexpr (((Slots::Field::location == Location::Cell && channels<typename Slots::Field> == 1) && ...)) {
                                    auto term   = lift.bind(input.fields...);
                                    auto& force = hold<decltype(term)>(std::move(term));
                                    if (curl && config.confinement->phase == b.phase) {
                                        bind(b.phase, force, *curl);
                                        curl = nullptr;
                                    } else bind(b.phase, force);
                                } else throw std::runtime_error("Buoyancy requires cell scalars");
                            };
                            if constexpr (spec.mode == BuoyancyMode::Combined) std::visit(attach, fields[b.smoke], fields[b.temperature]);
                            else std::visit(attach, fields[spec.mode == BuoyancyMode::Smoke ? b.smoke : b.temperature]);
                        },
                        "buoyancy");
                }
                if (curl) bind(config.confinement->phase, *curl);
                for (const auto& drive : config.drives) {
                    const auto& g = config.geometry[drive.geometry];
                    select(
                        compiled::Velocity<Advance>::drives, compiled::Drive{g.shape, g.falloff, drive.mode, drive.samples.has_value()},
                        [&]<std::size_t i> {
                            static constexpr auto spec = compiled::Velocity<Advance>::drives[i];
                            auto mask                  = region<spec.shape, spec.falloff>(drive.geometry, 0.);
                            std::conditional_t<spec.discrete, typename Cells::ReadView, float3> input{};
                            if constexpr (spec.discrete) {
                                auto& data = hold<Cells>(stream, pool);
                                initialize(data, *drive.samples);
                                input = data.read_view();
                            }
                            auto& term = hold<VelocitySource<spec.mode, decltype(input), decltype(mask)>>(input, mask, drive.rate.at(0));
                            timeline.animate(
                                drive.phase,
                                [this, &term, &drive](double t) {
                                    constexpr auto s = compiled::Velocity<Advance>::drives[i];
                                    if constexpr (!s.discrete) term.value = vector3(drive.value.at(t));
                                    if constexpr (s.shape != Shape::Mask) term.mask = region<s.shape, s.falloff>(drive.geometry, t);
                                    term.rate = drive.rate.at(t);
                                },
                                drive.value, drive.rate, g.center, g.radii, g.width);
                            if (drive.phase == Phase::Final) step.add_final_force(term);
                            else if constexpr (spec.mode == VelocityMode::Target) step.add_relaxation(term);
                            else if constexpr (spec.mode == VelocityMode::Acceleration) step.add_force(term);
                            else throw std::runtime_error("Set velocity requires final phase");
                        },
                        "velocity drive");
                }
            }

            void create_fields() {
                for (const auto& cfg : config.fields) {
                    const auto* trace = std::get_if<CharacteristicConfig>(&cfg.transport);
                    const auto* flux  = std::get_if<FluxConfig>(&cfg.transport);
                    const bool found  = match_type<typename compiled::Fields<Advance>::Types>([&]<typename Slots> {
                        if (cfg.site != Slots::Field::location || cfg.storage != Slots::Field::layout || cfg.precision != precision<typename Slots::Field> || cfg.channels != channels<typename Slots::Field>) return false;
                        if ((flux && flux->coupled) != Slots::stage_coupled) return false;
                        const auto supports = [](const auto& methods, const auto& value) { return std::find(methods.begin(), methods.end(), value) != methods.end(); };
                        if (trace && !supports(compiled::Transport<Advance, Slots>::characteristic, *trace)) return false;
                        if (flux && !supports(compiled::Transport<Advance, Slots>::flux, *flux)) return false;
                        if (cfg.diffusion && !supports(compiled::Transport<Advance, Slots>::diffusion, cfg.diffusion->scheme)) return false;
                        fields.emplace_back(std::in_place_type<FieldState<Slots>>, multi, stream, pool);
                        return true;
                    });
                    if (!found) throw std::runtime_error("No compiled field configuration for " + cfg.name);
                }

                enum struct Visit { Pending, Initializing, Ready };
                std::vector<Visit> status(fields.size());
                const auto initialize_field = [&](auto& self, unsigned id) -> void {
                    if (status[id] == Visit::Ready) return;
                    if (status[id] == Visit::Initializing) throw std::runtime_error("Cyclic initial field reference: " + config.fields[id].name);
                    status[id]          = Visit::Initializing;
                    const auto& initial = config.fields[id].initial;
                    if (const auto* other = std::get_if<unsigned>(&initial)) {
                        self(self, *other);
                        std::visit(
                            [this]<typename Dst, typename Src>(FieldState<Dst>& dst, const FieldState<Src>& src) {
                                if constexpr (Src::Field::location == Dst::Field::location && channels<typename Src::Field> == channels<typename Dst::Field>) ControlVolume<typename Dst::Field>::template launch<CopyField>(stream, src.fields[0].read_view(), dst.fields[0].write_view());
                                else throw std::runtime_error("Initial field requires matching location and channel count");
                            },
                            fields[id], fields[*other]);
                    } else std::visit([&](auto& field) { initialize(field.fields[0], initial); }, fields[id]);
                    status[id] = Visit::Ready;
                };
                for (unsigned i = 0; i < fields.size(); ++i) initialize_field(initialize_field, i);
            }

            template <std::size_t i, typename Slots>
            void bind_characteristic(FieldState<Slots>& field) {
                auto& slots                 = field.fields;
                static constexpr auto t     = compiled::Transport<Advance, Slots>::characteristic[i];
                using Op                    = Advection<t.method, t.filter, t.limiter, 2>;
                static constexpr bool reuse = t.method == AdvectionMethod::BFECC && detail::LinearPrediction<typename Slots::Field>;
                if constexpr (t.texture) {
                    const auto desc   = TextureSampler<typename Slots::Field>::descriptor();
                    const auto first  = field.textures[0].emplace((slots.half ? *slots.half : slots[0]).storage.array, desc).texture;
                    const auto second = slots.half ? first : field.textures[1].emplace(slots[1].storage.array, desc).texture;
                    const std::array textures{first, second};
                    step.template add_field<Op, Trajectory<typename Advance::Domain, t.trace, t.segments>, t.velocity_filter, t.carrier, reuse>(slots, field.exterior, textures);
                } else step.template add_field<Op, Trajectory<typename Advance::Domain, t.trace, t.segments>, t.velocity_filter, t.carrier, reuse>(slots, field.exterior);
            }

            template <typename Slots>
            void bind_field(unsigned id, FieldState<Slots>& field) {
                const auto& cfg = config.fields[id];
                auto& slots     = field.fields;
                auto& output    = simulation.fields.emplace_back();
                output.name     = cfg.name;
                output.read     = [this, &slots] {
                    const auto read = slots[state.current].read_view();
                    FieldView view{.lower = Slots::Field::GhostLayers::lower, .site = Slots::Field::location, .precision = precision<typename Slots::Field>, .storage = Slots::Field::layout, .channels = channels<typename Slots::Field>};
                    if constexpr (Slots::Field::layout == Storage::Array) view.surface = read.memory.surface;
                    else {
                        view.data         = read.memory.data;
                        view.row_stride   = Slots::Field::Memory::stride_y;
                        view.slice_stride = Slots::Field::Memory::stride_z;
                    }
                    return view;
                };
                const auto sample = [&cfg](double time) {
                    return six_faces([&](int i) -> typename Slots::Field::Value {
                        const auto q = cfg.exterior[i].at(time);
                        if constexpr (channels<typename Slots::Field> == 1) return q[0];
                        else if constexpr (channels<typename Slots::Field> == 2) return {q[0], q[1]};
                        else return {q[0], q[1], q[2], q[3]};
                    });
                };
                const auto update = [sample, &field](double start, double end) { field.exterior = {sample(start), sample(end)}; };
                update(0., 0.);
                if (std::any_of(cfg.exterior.begin(), cfg.exterior.end(), [](const auto& e) { return !e.keys.empty(); })) {
                    if constexpr (Slots::stage_coupled) timeline.stages.emplace_back([sample, &field](double time) { field.exterior.current = sample(time); });
                    else timeline.intervals.emplace_back(update);
                }
                Dissipation* decay = nullptr;
                if (cfg.half_life) {
                    if (!Slots::stage_coupled && cfg.decay_phase == Phase::Stage) throw std::runtime_error("Stage dissipation requires coupled flux");
                    decay = &field.decay.emplace();
                    timeline.animate(cfg.decay_phase, [decay, &cfg](double t) { *decay = Dissipation::half_life(cfg.half_life->at(t)); }, *cfg.half_life);
                }
                if (const auto* flux = std::get_if<FluxConfig>(&cfg.transport)) {
                    select(
                        compiled::Transport<Advance, Slots>::flux, *flux,
                        [&]<std::size_t i> {
                            static constexpr auto t = compiled::Transport<Advance, Slots>::flux[i];
                            using Op                = Flux<t.scheme.reconstruction, t.scheme.slope, FluxStorage::Recomputed, t.limit, t.scheme.form>;
                            if constexpr (Slots::stage_coupled) {
                                if (decay && cfg.decay_phase == Phase::Stage) {
                                    step.template add_coupled<Op>(slots, field.exterior.current, nullptr, *decay);
                                    decay = nullptr;
                                } else step.template add_coupled<Op>(slots, field.exterior.current, nullptr);
                            } else step.template add_flux<Op, t.integration, t.carrier>(slots, field.exterior, nullptr);
                        },
                        cfg.name + " flux");
                }
                if (cfg.diffusion) {
                    const auto& diff = *cfg.diffusion;
                    select_diffusion<compiled::Transport<Advance, Slots>::diffusion>(
                        diff,
                        [&]<typename Op, std::size_t i>(auto budget) {
                            static constexpr auto d = compiled::Transport<Advance, Slots>::diffusion[i];
                            auto& op                = hold<Op>();
                            op.boundary.conditions  = six_faces([&](int i) { return FaceCondition{diff.condition[i], diff.a[i], diff.b[i]}; });
                            auto update             = [&op, &diff](double start, double end) {
                                op.boundary.start = six_faces([&](int i) { return diff.values[i].at(start); });
                                op.boundary.end   = six_faces([&](int i) { return diff.values[i].at(end); });
                            };
                            update(0., 0.);
                            if (std::any_of(diff.values.begin(), diff.values.end(), [](const auto& value) { return !value.keys.empty(); })) timeline.intervals.emplace_back(update);
                            op.coefficient = diff.coefficient.at(0.);
                            if (!diff.coefficient.keys.empty()) timeline.starts.emplace_back([&op, &diff](double time) { op.coefficient = diff.coefficient.at(time); });
                            if constexpr (!d.splitting) step.add_stage_source(slots, op);
                            else step.template add_diffusion<*d.splitting>(id, slots, op, budget, nullptr);
                            if constexpr (!Op::implicit)
                                if (timeline.limits) (!d.splitting ? timeline.stage_rates : timeline.split_rates).emplace_back([&op] { return op.template explicit_rate<typename Slots::Field>(); });
                        },
                        cfg.name + " diffusion");
                }
                if (const auto* trace = std::get_if<CharacteristicConfig>(&cfg.transport)) select(compiled::Transport<Advance, Slots>::characteristic, *trace, [&]<std::size_t i> { bind_characteristic<i>(field); }, cfg.name + " transport");
                const auto count = std::count_if(config.emitters.begin(), config.emitters.end(), [id](const auto& input) { return input.field == id && input.phase == Phase::After; });
                if constexpr (Slots::Field::location == Location::Cell && channels<typename Slots::Field> == 1) {
                    if (decay && count != 1 && config.time.decay_first) step.add_update(slots, *decay);
                    for (const auto& source : config.emitters) {
                        if (source.field != id) continue;
                        const auto& g = config.geometry[source.geometry];
                        select(
                            compiled::Transport<Advance, Slots>::sources, compiled::Source{g.shape, g.falloff, source.mode},
                            [&]<std::size_t i> {
                                static constexpr auto spec = compiled::Transport<Advance, Slots>::sources[i];
                                auto mask                  = region<spec.shape, spec.falloff>(source.geometry, 0.);
                                auto& term                 = hold<ScalarSource<spec.mode, decltype(mask), float>>(mask, source.value.at(0), source.rate.at(0));
                                timeline.animate(
                                    source.phase,
                                    [this, &term, &source](double time) {
                                        constexpr auto s = compiled::Transport<Advance, Slots>::sources[i];
                                        if constexpr (s.shape != Shape::Mask) term.mask = region<s.shape, s.falloff>(source.geometry, time);
                                        term.value = source.value.at(time);
                                        term.rate  = source.rate.at(time);
                                    },
                                    source.value, source.rate, g.center, g.radii, g.width);
                                if (source.phase == Phase::Stage) {
                                    if constexpr (Slots::stage_coupled && (spec.mode == SourceMode::Add || spec.mode == SourceMode::Relax || spec.mode == SourceMode::Multiply)) step.add_stage_source(slots, term);
                                    else throw std::runtime_error("Stage source requires coupled flux and a rate");
                                } else if (decay && count == 1) {
                                    if (config.time.decay_first) step.add_update(slots, *decay, term);
                                    else step.add_update(slots, term, *decay);
                                } else step.add_update(slots, term);
                            },
                            cfg.name + " source");
                    }
                    if (decay && count != 1 && !config.time.decay_first) step.add_update(slots, *decay);
                } else if (decay || std::any_of(config.emitters.begin(), config.emitters.end(), [id](const auto& input) { return input.field == id; })) throw std::runtime_error("Updates require cell scalars");
            }

            BoundaryValues<float> boundary(double at) const {
                return six_faces([&](int i) { return config.domain.boundaries[i].value.at(at); });
            }

            template <typename Target>
            void start(Target target) {
                if (config.pressure.initial_projection) step.project_initial(values, target);
                else if constexpr (!mac) step.pressure.projection.template reconstruct_faces<detail::Defect::Reconstruct>(state.cell[0].read_view(), state.face[0].write_view(), values, stream, nullptr);
                else step.pressure.projection.boundary.prepare_faces(state.face[0].write_view(), values, stream);
                simulation.advance = [this, target](Duration duration) {
                    const auto* steps    = std::get_if<unsigned>(&duration);
                    const unsigned count = steps ? *steps : std::numeric_limits<unsigned>::max();
                    const double end     = steps ? std::numeric_limits<double>::infinity() : std::get<double>(duration);
                    if (profile) profile->timing.reset();
                    const int total = profile ? profile->timing.begin(StepPhase::Total, 0) : -1;
                    for (unsigned i = 0; i < count; ++i) {
                        const double remaining = end - timeline.time;
                        if (remaining <= 0.) break;
                        timeline.begin(remaining);
                        if constexpr (Advance::fixed) step.advance_async(timeline.dt, values, target);
                        else step.advance_checked(timeline.dt, values, target);
                        timeline.time += timeline.dt;
                    }
                    if (profile) profile->timing.end(total);
                    step.copy_status_async(*readback.data());
                    simulation.metrics.step = step.submitted;
                    simulation.metrics.time = timeline.time;
                };
            }

            SimulationState(const SimulationConfig& cfg, const cudaUUID_t& uuid, const FlowConditions& conditions, bool timed)
                : config(cfg),
                  step(state, conditions, cfg.velocity.prediction, stream, pool) {
                std::memcpy(simulation.uuid.data(), uuid.bytes, simulation.uuid.size());

                masks.resize(config.geometry.size());
                for (unsigned id = 0; id < config.geometry.size(); ++id) {
                    const auto& g = config.geometry[id];
                    if (g.shape != Shape::Mask) continue;
                    auto& mask = masks[id].emplace(stream, pool);
                    if (g.mask.size() != Cell::active_box.size()) throw std::runtime_error("Incorrect mask sample count");
                    const auto result = cudaMemcpyAsync(mask.write_view().memory.data, g.mask.data(), Cell::Memory::byte_count, cudaMemcpyHostToDevice, stream.get());
                    if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
                }
                if constexpr (mac) initialize(state.face[state.current], config.velocity.initial);
                else initialize(state.cell[0], config.velocity.initial);
                create_fields();

                values         = boundary(0.);
                const auto& bc = config.domain.boundaries;
                if (std::any_of(bc.begin(), bc.end(), [](const auto& f) { return !f.value.keys.empty(); })) step.boundary_at = [this](float fraction) { return boundary(timeline.time + fraction * timeline.dt); };
                const auto sample = [&bc](double t) { return six_faces([&](int i) { return vector3(bc[i].velocity.at(t)); }); };
                exterior          = {sample(0.), sample(0.)};
                if (std::any_of(bc.begin(), bc.end(), [](const auto& f) { return !f.velocity.keys.empty(); })) {
                    if (std::holds_alternative<MomentumConfig>(config.velocity.transport)) timeline.stages.emplace_back([this, sample](double t) { exterior.current = sample(t); });
                    else timeline.intervals.emplace_back([this, sample](double a, double b) { exterior = {sample(a), sample(b)}; });
                }
                bind_velocity(conditions);
                bind_pressure();

                for (unsigned i = 0; i < fields.size(); ++i) std::visit([&](auto& field) { bind_field(i, field); }, fields[i]);
                bind_forces();
                if (!timeline.stages.empty())
                    step.on_stage = [this](Stage stage) {
                        for (const auto& update : timeline.stages) update(timeline.time + stage.input * timeline.dt);
                    };
                if (timeline.limits) {
                    const auto bind_clock = [&]<bool dual>() {
                        auto& clock       = hold<TimeStep<typename Advance::Faces, dual>>(stream, pool);
                        timeline.adaptive = [this, &clock](StepLimits limits, double remaining) { return clock.adaptive(state.face[state.current].read_view(), limits, remaining); };
                    };
                    if constexpr (compiled::Velocity<Advance>::momentum.empty()) bind_clock.template operator()<false>();
                    else if constexpr (compiled::Velocity<Advance>::characteristic.empty()) bind_clock.template operator()<true>();
                    else if (std::holds_alternative<MomentumConfig>(config.velocity.transport)) bind_clock.template operator()<true>();
                    else bind_clock.template operator()<false>();
                }
                step.prepare();
                std::visit(
                    [this](const auto& data) {
                        if constexpr (std::same_as<std::remove_cvref_t<decltype(data)>, std::monostate>) start(nullptr);
                        else {
                            expansion.emplace(stream, pool);
                            initialize(*expansion, data);
                            start(expansion->read_view());
                        }
                    },
                    config.pressure.expansion);
                simulation.check = [this] {
                    stream.sync();
                    readback.data()->raise();
                };
                if (timed) {
                    profile.emplace(stream, step, config, simulation.metrics);
                    simulation.collect = [this] { profile->collect(simulation.metrics); };
                }
            }
        };
    }

    void Simulation::run(const SimulationConfig& config, bool profile, const std::function<void(Simulation&)>& execute) {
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
            const auto conditions = six_faces([&](int i) {
                const auto& f = domain.boundaries[i];
                return FlowFace{f.kind, f.a, f.b};
            });
            SimulationState<Advance> state(config, gpu.uuid, conditions, profile);
            execute(state.simulation);
            return true;
        };
        if (!match_type<compiled::Steps>(launch)) throw std::runtime_error("No compiled step for this domain, velocity, integration and pressure operator");
    }
}
