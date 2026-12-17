#include "../fluid/buoyancy.cuh"
#include "../fluid/confinement.cuh"
#include "../fluid/diffusion.cuh"
#include "../fluid/momentum.cuh"
#include "../fluid/step.cuh"
#include "../fluid/time_step.cuh"
#include "simulation.cuh"
#include "specializations.cuh"
#include <bitset>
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

        enum StageIndex : unsigned { Total, VelocityStage, Forces, ViscosityStage, PressureSolve, ProjectionStage, Coupled, DiffusionStage, Sources, StageCount };

        template <typename F>
        constexpr int channels = sizeof(typename F::Value) / sizeof(float);

        template <typename F>
        constexpr Precision precision = sizeof(typename F::Format::Element) == sizeof(typename F::Value) ? Precision::Single : Precision::Half;

        template <typename Choices>
        bool match_type(const auto& bind) {
            return [&]<std::size_t... i>(std::index_sequence<i...>) { return (bind.template operator()<std::tuple_element_t<i, Choices>>() || ...); }(std::make_index_sequence<std::tuple_size_v<Choices>>{});
        }

        compiled::DiffusionScheme scheme(const DiffusionConfig& cfg) { return {cfg.method, cfg.order, cfg.implicit ? cfg.implicit->solver : KrylovMethod::CG, cfg.implicit ? cfg.implicit->reduction : Precision::Single, !cfg.splitting, cfg.splitting.value_or(Splitting::Lie)}; }

        struct InitialData {
            float4 value;
            const float* samples;
            int stride, offset;
            Shape shape;
            Falloff falloff;
            float3 center, radii;
            float width;
            const float* mask;

            template <typename Write>
            __device__ static void run(int3 p, Write dst, InitialData data) {
                constexpr auto n = Write::Lattice::active_box.extent;
                const int index  = (p.z * n.y + p.y) * n.x + p.x;
                float scale      = 1.f;
                if (data.shape == Shape::Mask) {
                    scale = detail::source_value<typename Write::Lattice, 2>(typename Field<typename Write::Lattice::Domain, FP32, Location::Cell, Storage::Linear, Write::Lattice::periodic, NoGhost>::ReadView{{data.mask}}, p);
                } else if (data.shape != Shape::Uniform) {
                    const auto pos = Write::Lattice::Domain::template index_to_world<Write::Lattice::location>(p);
                    const float x = fabsf(pos.x - data.center.x), y = fabsf(pos.y - data.center.y), z = fabsf(pos.z - data.center.z);
                    const float3 r = data.radii;
                    float d;
                    if (data.shape == Shape::Sphere) d = r.x - sqrtf(x * x + y * y + z * z);
                    else if (data.shape == Shape::Box) d = fminf(r.x - x, fminf(r.y - y, r.z - z));
                    else if (data.shape == Shape::CylinderX) d = fminf(r.x - x, r.y - sqrtf(y * y + z * z));
                    else if (data.shape == Shape::CylinderY) d = fminf(r.y - y, r.x - sqrtf(x * x + z * z));
                    else d = fminf(r.z - z, r.x - sqrtf(x * x + y * y));
                    if (data.falloff == Falloff::Hard) scale = float(d >= 0);
                    else if (data.falloff == Falloff::Linear) scale = SourceBounds::weight<Falloff::Linear>(d, data.width);
                    else scale = SourceBounds::weight<Falloff::Smoothstep>(d, data.width);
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

            static typename Slots::Field allocate(cuda::stream_ref stream, cuda::device_memory_pool& pool) {
                if constexpr (Slots::Field::layout == Storage::Array) return typename Slots::Field();
                else return typename Slots::Field(stream, pool);
            }

            FieldState(bool multi, cuda::stream_ref stream, cuda::device_memory_pool& pool)
                : storage{allocate(stream, pool), allocate(stream, pool)},
                  fields(storage, multi, stream, pool) {}
        };

        template <typename Advance>
        struct SimulationState {
            static constexpr auto axes       = Advance::axes;
            static constexpr bool periodic   = Advance::periodic;
            static constexpr bool projected  = Advance::projected;
            static constexpr bool prescribed = Advance::prescribed;
            static constexpr bool multi      = Advance::multi;
            static constexpr bool mac        = Advance::mac;
            static constexpr int order       = [] {
                if constexpr (projected) return Advance::PressureType::Operator::accuracy;
                else return 2;
            }();
            using Cell  = Field<typename Advance::Domain, FP32, Location::Cell, Storage::Linear, axes, NoGhost>;
            using Cells = std::conditional_t<mac, VectorField<typename Advance::Domain, FP32, VectorLayout::Cell, Storage::Linear, axes, NoGhost>, typename Advance::Velocity>;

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
            std::vector<cuda::buffer<float, cuda::mr::device_accessible>> uploads;
            std::bitset<StageCount> active;
            std::array<unsigned, StageCount> stage_index{};
            BoundaryValues<float> values{};
            AdvectionValues<float3> exterior{};
            std::vector<std::function<void(double)>> stages, ends;
            std::vector<std::function<void(double, double)>> intervals;
            std::vector<std::function<float()>> split_rates, stage_rates;
            std::function<float(StepLimits, double)> adaptive;
            std::optional<Timing<StepPhase>> timing;
            std::optional<Timing<StageIndex>> frame;
            decltype(cuda::make_pinned_buffer<ExecutionStatus>(stream, 1, cuda::no_init)) readback = cuda::make_pinned_buffer<ExecutionStatus>(stream, 1, cuda::no_init);
            Advance step;
            Simulation simulation{stream.get(), {}, config.domain.geometry, config.velocity.layout, config.time.stop};
            double time{};
            float dt{};

            template <typename T, typename... Args>
            T& hold(Args&&... args) {
                std::unique_ptr<void, void (*)(void*)> item(new T(std::forward<Args>(args)...), [](void* p) { delete static_cast<T*>(p); });
                return *static_cast<T*>(resources.emplace_back(std::move(item)).get());
            }

            void animate(Phase phase, auto action, const auto&... inputs) {
                action(0.);
                if ((!inputs.keys.empty() || ...)) (phase == Phase::Stage ? stages : ends).emplace_back(std::move(action));
            }

            const float* upload(const std::vector<float>& data) {
                auto buffer = cuda::make_buffer<float>(stream, pool.as_ref(), data.size(), cuda::no_init);
                auto status = cudaMemcpyAsync(buffer.data(), data.data(), sizeof(float) * data.size(), cudaMemcpyHostToDevice, stream.get());
                if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
                return uploads.emplace_back(std::move(buffer)).data();
            }

            template <typename F>
            void initialize(F& dst, const std::vector<float>& data, const Geometry* mask) {
                constexpr bool split   = std::is_void_v<typename F::WriteView::Lattice>;
                constexpr int channels = sizeof(typename F::Value) / sizeof(float);
                constexpr auto count   = [] {
                    if constexpr (split) return F::X::active_box.size() + F::Y::active_box.size() + F::Z::active_box.size();
                    else return F::WriteView::Lattice::active_box.size() * (sizeof(typename F::Value) / sizeof(float));
                }();
                InitialData init{.stride = split ? 1 : channels, .shape = Shape::Uniform};
                if (data.size() == count) init.samples = upload(data);
                else if (!data.empty()) {
                    if (data.size() != channels) throw std::runtime_error("Incorrect field sample count");
                    std::memcpy(&init.value, data.data(), channels * sizeof(float));
                }
                if (mask) {
                    init.shape   = mask->shape;
                    init.falloff = mask->falloff;
                    init.center  = vector3(mask->center.at(0));
                    init.radii   = vector3(mask->radii.at(0));
                    init.width   = mask->width.at(0);
                    if (mask->shape == Shape::Mask) {
                        if (mask->mask.size() != Cell::active_box.size()) throw std::runtime_error("Incorrect mask sample count");
                        init.mask = upload(mask->mask);
                    }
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

            void initialize(auto& dst, const InitialConfig& initial) {
                if (const auto* data = std::get_if<std::vector<float>>(&initial)) initialize(dst, *data, nullptr);
                else if (const auto* masked = std::get_if<GeometricInitial>(&initial)) initialize(dst, masked->value, &masked->geometry);
                else if (std::holds_alternative<std::monostate>(initial)) initialize(dst, {}, nullptr);
                else throw std::runtime_error("Expected direct field initial data");
            }

            template <Shape shape, Falloff falloff>
            auto region(const Geometry& g, double t) {
                const auto c  = vector3(g.center.at(t));
                const auto r  = g.radii.at(t);
                const float w = g.width.at(t);
                if constexpr (shape == Shape::Sphere) return Sphere<falloff>{c, r[0], w};
                else if constexpr (shape == Shape::Box) return Box<falloff>{c, vector3(r), w};
                else if constexpr (shape == Shape::Mask) {
                    auto& data = hold<Cell>(stream, pool);
                    initialize(data, g.mask, nullptr);
                    return data.read_view();
                } else {
                    constexpr int axis = int(shape) - int(Shape::CylinderX);
                    return Cylinder<falloff, Axis(axis)>{c, r[axis == 0 ? 1 : 0], r[axis], w};
                }
            }

            void bind_pressure() {
                const auto& cfg = *config.pressure;
                const auto& bc  = step.pressure.projection.boundary.pressure;
                compiled::PressureSolver key{compiled::PressureMethod::FFT};
                const MultigridConfig* hierarchy = nullptr;
                int restart                      = 0;
                if (cfg.iteration) {
                    const auto& iter = *cfg.iteration;
                    key.reduction    = iter.reduction;
                    key.guess        = iter.guess;
                    if (const auto* krylov = std::get_if<KrylovConfig>(&iter.algorithm)) {
                        restart = krylov->restart;
                        switch (krylov->method) {
                        case KrylovMethod::CG: key.method = compiled::PressureMethod::CG; break;
                        case KrylovMethod::DiagonalPCG: key.method = compiled::PressureMethod::DiagonalPCG; break;
                        case KrylovMethod::CachedDiagonalPCG: key.method = compiled::PressureMethod::CachedDiagonalPCG; break;
                        case KrylovMethod::MGPCG:
                            key.method = compiled::PressureMethod::MGPCG;
                            hierarchy  = &*krylov->multigrid;
                            break;
                        }
                    } else {
                        key.method = compiled::PressureMethod::Multigrid;
                        hierarchy  = &std::get<MultigridConfig>(iter.algorithm);
                    }
                    if (hierarchy) {
                        key.levels        = hierarchy->levels;
                        key.interpolation = hierarchy->interpolation;
                        key.smoother      = hierarchy->smoother;
                        key.inner         = hierarchy->reduction;
                    }
                }
                select(
                    compiled::Pressure<typename Advance::PressureType::Operator>::solvers, key,
                    [&]<std::size_t i> {
                        static constexpr auto p = compiled::Pressure<typename Advance::PressureType::Operator>::solvers[i];
                        using Real              = std::conditional_t<p.reduction == Precision::Double, double, float>;
                        const auto krylov       = [&]<KrylovMethod method>(auto& system, auto diagonal) {
                            using Solver     = Krylov<typename Advance::Domain, axes, Real, 256, 4096, Location::Cell>;
                            const auto& iter = *cfg.iteration;
                            if constexpr (Advance::fixed) step.template bind_krylov<method, p.guess, Solver, MultigridProjection::Fused>(system, FixedBudget{iter.iterations, restart}, diagonal);
                            else {
                                const auto& t = *iter.tolerance;
                                step.template bind_krylov<method, p.guess, Solver, MultigridProjection::Fused>(system, Tolerance<Real>{Real(t.absolute), Real(t.relative), iter.iterations, t.interval, restart}, diagonal);
                            }
                        };
                        if constexpr (p.method == compiled::PressureMethod::Multigrid || p.method == compiled::PressureMethod::MGPCG) {
                            using MG = Multigrid<typename Advance::Domain, axes, p.levels, p.interpolation, p.smoother, std::conditional_t<std::same_as<typename Advance::PressureType::Operator::Beta, float>, float, void>, std::conditional_t<p.inner == Precision::Double, double, float>, ColorMapping::CompactX>;
                            typename MG::Smoothing smoothing{hierarchy->sweeps, hierarchy->coarse_steps, p.smoother == RelaxationMethod::RedBlackGaussSeidel ? 1.f : hierarchy->omega};
                            auto& mg = [&]() -> MG& {
                                if constexpr (std::same_as<typename Advance::PressureType::Operator::Beta, float>) return hold<MG>(bc, std::get<float>(cfg.coefficient), smoothing);
                                else return hold<MG>(bc, smoothing);
                            }();
                            if constexpr (p.method == compiled::PressureMethod::MGPCG) krylov.template operator()<KrylovMethod::MGPCG>(mg, nullptr);
                            else if constexpr (Advance::fixed) step.template bind_multigrid<p.guess>(mg, typename MG::FixedBudget{cfg.iteration->iterations});
                            else {
                                const auto& t = *cfg.iteration->tolerance;
                                step.template bind_multigrid<p.guess>(mg, typename MG::Tolerance{Real(t.absolute), Real(t.relative), cfg.iteration->iterations, t.interval});
                            }
                        } else {
                            const auto matrix = [&] {
                                if constexpr (std::same_as<typename Advance::PressureType::Operator::Beta, float>) return typename Advance::PressureType::Operator(bc, std::get<float>(cfg.coefficient));
                                else if constexpr (Advance::PressureType::Operator::constant_coefficient) return typename Advance::PressureType::Operator(bc);
                                else {
                                    auto& beta       = coefficients.emplace(stream, pool);
                                    const auto& data = std::get<FaceCoefficients>(cfg.coefficient);
                                    initialize(beta.x, data[0], nullptr);
                                    initialize(beta.y, data[1], nullptr);
                                    initialize(beta.z, data[2], nullptr);
                                    return typename Advance::PressureType::Operator(bc, beta.read_view());
                                }
                            }();
                            if constexpr (p.method == compiled::PressureMethod::FFT) step.bind_fft(matrix);
                            else if constexpr (p.method == compiled::PressureMethod::CG) krylov.template operator()<KrylovMethod::CG>(matrix, nullptr);
                            else if constexpr (p.method == compiled::PressureMethod::DiagonalPCG) krylov.template operator()<KrylovMethod::DiagonalPCG>(matrix, nullptr);
                            else if constexpr (p.method == compiled::PressureMethod::CachedDiagonalPCG) {
                                inverse.emplace(stream, pool);
                                matrix.inverse_diagonal(inverse->write_view(), stream);
                                krylov.template operator()<KrylovMethod::CachedDiagonalPCG>(matrix, inverse->read_view());
                            }
                        }
                    },
                    "pressure solver");
                if (!cfg.potential.empty()) initialize(step.pressure.phi, cfg.potential, nullptr);
            }

            void bind_velocity(const FlowConditions& conditions) {
                const auto& v          = config.velocity;
                const bool independent = v.prediction == Prediction::Independent;
                step.incremental_faces = v.prediction == Prediction::Incremental;
                if constexpr (!prescribed) {
                    if (const auto* characteristic = std::get_if<CharacteristicConfig>(&v.transport)) {
                        select(
                            compiled::Velocity<Advance>::characteristic, *characteristic,
                            [&]<std::size_t i> {
                                static constexpr auto t = compiled::Velocity<Advance>::characteristic[i];
                                static_assert(!t.texture);
                                static constexpr bool reuse = t.method == AdvectionMethod::BFECC && std::same_as<typename Advance::Faces::Format, FP32>;
                                const auto bind             = [&](auto&... input) {
                                    step.template bind_velocity<Advection<t.method, t.filter, t.limiter, 2>, Trajectory<typename Advance::Domain, t.trace, t.segments>, t.velocity_filter, reuse>(input...);
                                    if constexpr (!mac)
                                        if (independent) step.template bind_face_prediction<Advection<t.method, t.filter, t.limiter, 2>, Trajectory<typename Advance::Domain, t.trace, t.segments>, t.velocity_filter, reuse>(input...);
                                };
                                if constexpr (periodic) bind();
                                else bind(exterior);
                            },
                            "velocity transport");
                    } else {
                        select(
                            compiled::Velocity<Advance>::momentum, std::get<MomentumConfig>(v.transport),
                            [&]<std::size_t i> {
                                static constexpr auto t = compiled::Velocity<Advance>::momentum[i];
                                using Op                = Momentum<t.reconstruction, t.form, t.slope, FluxStorage::Recomputed, true>;
                                if constexpr (mac) step.template bind_momentum<Op, false>(exterior.current, nullptr, nullptr);
                                else if (independent) step.template bind_momentum<Op, true>(exterior.current, nullptr, nullptr);
                                else step.template bind_momentum<Op, false>(exterior.current, nullptr, nullptr);
                            },
                            "momentum transport");
                    }
                }
                if (!v.viscosity) return;
                const auto& visc = *v.viscosity;
                select(
                    compiled::Velocity<Advance>::viscosity, scheme(visc),
                    [&]<std::size_t i> {
                        static constexpr auto d = compiled::Velocity<Advance>::viscosity[i];
                        using Op                = Diffusion<d.method, d.order, d.solver, std::conditional_t<d.reduction == Precision::Double, double, float>>;
                        auto& op                = hold<Viscosity<Op>>(visc.coefficient.at(0), conditions, values, values);
                        intervals.emplace_back([this, &op, &visc, conditions](double start, double end) { op = Viscosity<Op>(visc.coefficient.at(start), conditions, boundary(start), boundary(end)); });
                        if constexpr (d.staged) step.add_stage_viscosity(op);
                        else step.bind_viscosity(op, d.splitting, visc.implicit ? FixedBudget{visc.implicit->iterations, visc.implicit->restart} : FixedBudget{});
                        if constexpr (!Op::implicit)
                            (d.staged ? stage_rates : split_rates).emplace_back([&op, independent] {
                                const auto rate = [&]<typename V>() {
                                    if constexpr (V::is_packed) return std::max({op.components[0].template explicit_rate<typename V::Packed>(), op.components[1].template explicit_rate<typename V::Packed>(), op.components[2].template explicit_rate<typename V::Packed>()});
                                    else return std::max({op.components[0].template explicit_rate<typename V::X>(), op.components[1].template explicit_rate<typename V::Y>(), op.components[2].template explicit_rate<typename V::Z>()});
                                };
                                if (!mac && independent) return std::max(rate.template operator()<typename Advance::Velocity>(), rate.template operator()<typename Advance::Faces>());
                                else return rate.template operator()<typename Advance::Velocity>();
                            });
                        active.set(ViscosityStage, !d.staged);
                        active.set(Forces, d.staged);
                    },
                    "viscosity");
            }

            void bind_forces() {
                const auto bind = [&](Phase phase, auto&... terms) {
                    if (phase == Phase::Stage) step.add_force(terms...);
                    else step.add_final_force(terms...);
                    active.set(Forces);
                };
                Confinement<VorticityStorage::Cached>* curl = nullptr;
                if (config.confinement) {
                    const auto& c = *config.confinement;
                    curl          = &confinement.emplace(c.strength.at(0), c.epsilon, c.length);
                    animate(c.phase, [curl, &c](double t) { curl->strength = c.strength.at(t); }, c.strength);
                }
                if (config.buoyancy) {
                    const auto& b = *config.buoyancy;
                    select(
                        compiled::Velocity<Advance>::buoyancy, b.spec,
                        [&]<std::size_t i> {
                            static constexpr auto spec = compiled::Velocity<Advance>::buoyancy[i];
                            auto& lift                 = hold<Buoyancy<spec.mode, spec.direction, spec.order>>();
                            animate(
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
                        compiled::Velocity<Advance>::drives, compiled::Drive{g.shape, g.falloff, drive.mode, !drive.samples.empty()},
                        [&]<std::size_t i> {
                            static constexpr auto spec = compiled::Velocity<Advance>::drives[i];
                            auto mask                  = region<spec.shape, spec.falloff>(g, 0.);
                            std::conditional_t<spec.discrete, typename Cells::ReadView, float3> input{};
                            if constexpr (spec.discrete) {
                                auto& data = hold<Cells>(stream, pool);
                                initialize(data, drive.samples, nullptr);
                                input = data.read_view();
                            }
                            auto& term = hold<VelocitySource<spec.mode, decltype(input), decltype(mask)>>(input, mask, drive.rate.at(0));
                            animate(
                                drive.phase,
                                [this, &term, &drive, &g](double t) {
                                    constexpr auto s = compiled::Velocity<Advance>::drives[i];
                                    if constexpr (!s.discrete) term.value = vector3(drive.value.at(t));
                                    if constexpr (s.shape != Shape::Mask) term.mask = region<s.shape, s.falloff>(g, t);
                                    term.rate = drive.rate.at(t);
                                },
                                drive.value, drive.rate, g.center, g.radii, g.width);
                            if (drive.phase == Phase::Final) step.add_final_force(term);
                            else if constexpr (spec.mode == VelocityMode::Target) step.add_relaxation(term);
                            else if constexpr (spec.mode == VelocityMode::Acceleration) step.add_force(term);
                            else throw std::runtime_error("Set velocity requires final phase");
                            active.set(Forces);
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
                        if ((trace && trace->texture && !periodic) != (Slots::Field::GhostLayers::lower.x != 0)) return false;
                        fields.emplace_back(std::in_place_type<FieldState<Slots>>, multi, stream, pool);
                        return true;
                    });
                    if (!found) throw std::runtime_error("No compiled storage for " + cfg.name);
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
                    constexpr auto address = periodic ? TextureAddress::Wrap : TextureAddress::Ghost;
                    const auto desc        = TextureSampler<typename Slots::Field, address>::descriptor();
                    const std::array textures{field.textures[0].emplace(slots[0].storage.array, desc).texture, field.textures[1].emplace(slots[1].storage.array, desc).texture};
                    if constexpr (periodic) step.template add_field<Op, Trajectory<typename Advance::Domain, t.trace, t.segments>, t.velocity_filter, t.carrier, reuse>(field.storage, textures);
                    else step.template add_field<Op, Trajectory<typename Advance::Domain, t.trace, t.segments>, t.velocity_filter, t.carrier, reuse>(field.storage, field.exterior, textures);
                } else if constexpr (periodic) step.template add_field<Op, Trajectory<typename Advance::Domain, t.trace, t.segments>, t.velocity_filter, t.carrier, reuse>(slots);
                else step.template add_field<Op, Trajectory<typename Advance::Domain, t.trace, t.segments>, t.velocity_filter, t.carrier, reuse>(slots, field.exterior);
            }

            template <typename Slots>
            void bind_field(unsigned id, FieldState<Slots>& field) {
                const auto& cfg = config.fields[id];
                auto& slots     = field.fields;
                auto& output    = simulation.fields.emplace_back();
                output.name     = cfg.name;
                output.read     = [this, &slots] {
                    const auto read = slots[state.current].read_view();
                    FieldView view{.lower = Slots::Field::GhostLayers::lower, .extent = Slots::Field::active_box.extent, .site = Slots::Field::location, .precision = precision<typename Slots::Field>, .storage = Slots::Field::layout, .channels = channels<typename Slots::Field>};
                    if constexpr (Slots::Field::layout == Storage::Array) view.surface = read.memory.surface;
                    else {
                        view.data         = read.memory.data;
                        view.row_stride   = Slots::Field::Memory::stride_y;
                        view.slice_stride = Slots::Field::Memory::stride_z;
                    }
                    return view;
                };
                if constexpr (!periodic) {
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
                        if constexpr (Slots::stage_coupled) stages.emplace_back([sample, &field](double time) { field.exterior.current = sample(time); });
                        else intervals.emplace_back(update);
                    }
                }
                Dissipation* decay = nullptr;
                if (cfg.half_life) {
                    if (!Slots::stage_coupled && cfg.decay_phase == Phase::Stage) throw std::runtime_error("Stage dissipation requires coupled flux");
                    decay = &field.decay.emplace();
                    animate(cfg.decay_phase, [decay, &cfg](double t) { *decay = Dissipation::half_life(cfg.half_life->at(t)); }, *cfg.half_life);
                }
                if (const auto* flux = std::get_if<FluxConfig>(&cfg.transport)) {
                    select(
                        compiled::Transport<Advance, Slots>::flux, *flux,
                        [&]<std::size_t i> {
                            static constexpr auto t = compiled::Transport<Advance, Slots>::flux[i];
                            using Op                = Flux<t.scheme.reconstruction, t.scheme.slope, FluxStorage::Recomputed, t.limit, t.scheme.form, t.faces, t.order>;
                            if constexpr (Slots::stage_coupled) {
                                if (decay && cfg.decay_phase == Phase::Stage) {
                                    step.template add_coupled<Op>(slots, field.exterior.current, nullptr, *decay);
                                    decay = nullptr;
                                } else step.template add_coupled<Op>(slots, field.exterior.current, nullptr);
                                active.set(Coupled);
                            } else step.template add_flux<Op, t.integration, t.carrier>(slots, field.exterior, nullptr);
                        },
                        cfg.name + " flux");
                } else {
                    select(compiled::Transport<Advance, Slots>::characteristic, std::get<CharacteristicConfig>(cfg.transport), [&]<std::size_t i> { bind_characteristic<i>(field); }, cfg.name + " transport");
                }
                if (cfg.diffusion) {
                    const auto& diff = *cfg.diffusion;
                    select(
                        compiled::Transport<Advance, Slots>::diffusion, scheme(diff),
                        [&]<std::size_t i> {
                            static constexpr auto d = compiled::Transport<Advance, Slots>::diffusion[i];
                            using Op                = Diffusion<d.method, d.order, d.solver, std::conditional_t<d.reduction == Precision::Double, double, float>>;
                            auto& op                = hold<Op>();
                            op.boundary.conditions  = six_faces([&](int i) { return FaceCondition{diff.condition[i], diff.a[i], diff.b[i]}; });
                            auto update             = [&op, &diff](double start, double end) {
                                op.coefficient    = diff.coefficient.at(start);
                                op.boundary.start = six_faces([&](int i) { return diff.values[i].at(start); });
                                op.boundary.end   = six_faces([&](int i) { return diff.values[i].at(end); });
                            };
                            update(0., 0.);
                            intervals.emplace_back(update);
                            if constexpr (d.staged) step.add_stage_source(slots, op);
                            else {
                                step.template add_diffusion<d.splitting>(slots, op, diff.implicit ? FixedBudget{diff.implicit->iterations, diff.implicit->restart} : FixedBudget{}, nullptr);
                                active.set(DiffusionStage);
                            }
                            if constexpr (!Op::implicit) (d.staged ? stage_rates : split_rates).emplace_back([&op] { return op.template explicit_rate<typename Slots::Field>(); });
                        },
                        cfg.name + " diffusion");
                }
                const auto count = std::count_if(config.emitters.begin(), config.emitters.end(), [id](const auto& input) { return input.field == id && input.phase == Phase::After; });
                if constexpr (Slots::Field::location == Location::Cell && channels<typename Slots::Field> == 1) {
                    if (decay || count) active.set(Sources);
                    if (decay && count != 1 && config.time.decay_first) step.add_update(slots, *decay);
                    for (const auto& source : config.emitters) {
                        if (source.field != id) continue;
                        const auto& g = config.geometry[source.geometry];
                        select(
                            compiled::Transport<Advance, Slots>::sources, compiled::Source{g.shape, g.falloff, source.mode},
                            [&]<std::size_t i> {
                                static constexpr auto spec = compiled::Transport<Advance, Slots>::sources[i];
                                auto mask                  = region<spec.shape, spec.falloff>(g, 0.);
                                auto& term                 = hold<ScalarSource<spec.mode, decltype(mask), float>>(mask, source.value.at(0), source.rate.at(0));
                                animate(
                                    source.phase,
                                    [this, &term, &source, &g](double time) {
                                        constexpr auto s = compiled::Transport<Advance, Slots>::sources[i];
                                        if constexpr (s.shape != Shape::Mask) term.mask = region<s.shape, s.falloff>(g, time);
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

            typename Advance::Faces& current_faces() {
                if constexpr (prescribed) return state.carrier;
                else return state.face[state.current];
            }

            template <typename Target>
            void start(Target target) {
                if constexpr (projected) {
                    if (config.pressure->project_initial) {
                        if (config.pressure->first == InitialGuess::Zero) step.template project_initial<InitialGuess::Zero>(values, target);
                        else step.template project_initial<InitialGuess::Existing>(values, target);
                    } else if constexpr (!mac) step.pressure.projection.template reconstruct_faces<Advance::PressureType::order, detail::Defect::Reconstruct>(state.cell[0].read_view(), state.face[0].write_view(), values, stream, nullptr);
                    else step.pressure.projection.prepare_faces(state.face[0].write_view(), values, stream);
                }
                const auto* limits    = std::get_if<AdaptiveStep>(&config.time.step);
                const auto& step_size = limits ? limits->max_dt : std::get<Track<float>>(config.time.step);
                simulation.advance    = [this, target, limits, &step_size](Duration duration) {
                    const auto* steps    = std::get_if<unsigned>(&duration);
                    const unsigned count = steps ? *steps : std::numeric_limits<unsigned>::max();
                    const double end     = steps ? std::numeric_limits<double>::infinity() : std::get<double>(duration);
                    if (frame) {
                        frame->reset();
                        timing->reset();
                    }
                    const int total = frame ? frame->begin(Total, 0) : -1;

                    for (unsigned i = 0; i < count; ++i) {
                        const double remaining = end - time;
                        if (remaining <= 0.) break;
                        dt = TimeStep<typename Advance::Faces, false, order>::fixed(step_size.at(time), remaining);
                        if (adaptive) {
                            for (const auto& update : intervals) update(time, time);
                            float split = 0.f, stage = 0.f;
                            for (const auto& rate : split_rates) split = std::max(split, rate());
                            for (const auto& rate : stage_rates) stage = std::max(stage, rate());
                            if (split > 0.f) dt = std::min(dt, 1.f / split);
                            dt = adaptive({dt, limits->displacement, limits->outflow, stage, stage > 0.f}, remaining);
                        }
                        for (const auto& update : intervals) update(time, time + dt);
                        for (const auto& update : ends) update(time + dt);
                        if constexpr (!projected) step.advance_async(dt);
                        else if constexpr (Advance::fixed) step.advance_async(dt, values, target);
                        else step.advance_checked(dt, values, target);
                        time += dt;
                    }
                    if (frame) frame->end(total);
                    step.copy_status_async(*readback.data());
                    simulation.metrics.step = step.submitted;
                    simulation.metrics.time = time;
                };
            }

            SimulationState(const SimulationConfig& cfg, const cudaUUID_t& uuid, const FlowConditions& conditions, bool profile)
                : config(cfg),
                  step(state, conditions, stream, pool) {
                std::memcpy(simulation.uuid.data(), uuid.bytes, simulation.uuid.size());
                active.set(Total);
                active.set(VelocityStage, !prescribed);
                active.set(PressureSolve, projected);
                active.set(ProjectionStage, projected);

                if constexpr (mac) initialize(current_faces(), config.velocity.initial);
                else initialize(state.cell[0], config.velocity.initial);
                create_fields();

                values = boundary(0.);
                if constexpr (!periodic) {
                    const auto& bc = config.domain.boundaries;
                    if (std::any_of(bc.begin(), bc.end(), [](const auto& f) { return !f.value.keys.empty(); })) step.boundary_at = [this](float fraction) { return boundary(time + fraction * dt); };
                    const auto sample = [&bc](double t) { return six_faces([&](int i) { return vector3(bc[i].velocity.at(t)); }); };
                    exterior          = {sample(0.), sample(0.)};
                    if (std::any_of(bc.begin(), bc.end(), [](const auto& f) { return !f.velocity.keys.empty(); })) {
                        if (std::holds_alternative<MomentumConfig>(config.velocity.transport)) stages.emplace_back([this, sample](double t) { exterior.current = sample(t); });
                        else intervals.emplace_back([this, sample](double a, double b) { exterior = {sample(a), sample(b)}; });
                    }
                }
                bind_velocity(conditions);
                if constexpr (projected) bind_pressure();

                for (unsigned i = 0; i < fields.size(); ++i) std::visit([&](auto& field) { bind_field(i, field); }, fields[i]);
                if constexpr (projected) bind_forces();
                else if (config.buoyancy || config.confinement || !config.drives.empty()) throw std::runtime_error("Forces require projected velocity");
                if (!stages.empty())
                    step.on_stage = [this](Stage stage, BoundaryValues<float>&) {
                        for (const auto& update : stages) update(time + stage.input * dt);
                    };
                if (std::holds_alternative<AdaptiveStep>(config.time.step)) {
                    const auto bind_clock = [&]<bool dual>() {
                        auto& clock = hold<TimeStep<typename Advance::Faces, dual, order>>(stream, pool);
                        adaptive    = [this, &clock](StepLimits limits, double remaining) { return clock.adaptive(current_faces().read_view(), limits, remaining); };
                    };
                    if constexpr (compiled::Velocity<Advance>::momentum.empty()) bind_clock.template operator()<false>();
                    else if constexpr (compiled::Velocity<Advance>::characteristic.empty()) bind_clock.template operator()<true>();
                    else if (std::holds_alternative<MomentumConfig>(config.velocity.transport)) bind_clock.template operator()<true>();
                    else bind_clock.template operator()<false>();
                }
                step.prepare();
                if constexpr (projected) {
                    if (!config.pressure->expansion.empty()) {
                        expansion.emplace(stream, pool);
                        initialize(*expansion, config.pressure->expansion, nullptr);
                        start(expansion->read_view());
                    } else start(nullptr);
                } else start(nullptr);
                uploads.clear();
                simulation.check = [this] {
                    stream.sync();
                    readback.data()->raise();
                };
                if (!profile) return;
                timing.emplace(stream, int(3 * fields.size()) + 36);
                frame.emplace(stream, 1);
                step.timing = &*timing;

                constexpr std::array names{"Simulation", "Velocity", "Forces", "Viscosity", "Pressure", "Projection", "Coupled", "Diffusion", "Sources"};
                auto& labels = simulation.metrics.labels;
                for (unsigned i = 0; i < Sources; ++i) {
                    if (!active[i]) continue;
                    stage_index[i] = unsigned(labels.size());
                    labels.emplace_back(names[i]);
                }
                const auto first_field = labels.size();
                for (unsigned i = 0; i < fields.size(); ++i) {
                    const bool coupled = std::visit([](const auto& field) { return field.fields.stage_coupled; }, fields[i]);
                    if (!coupled) labels.emplace_back(simulation.fields[i].name);
                }
                if (active[Sources]) {
                    stage_index[Sources] = unsigned(labels.size());
                    labels.emplace_back(names[Sources]);
                }
                simulation.metrics.ms.resize(labels.size());
                simulation.collect = [this, first_field] {
                    auto& ms = simulation.metrics.ms;
                    std::fill(ms.begin(), ms.end(), 0.f);
                    frame->collect(false);
                    timing->collect(false);
                    ms[stage_index[Total]] = frame->records.front().ms;
                    for (const auto& row : timing->records) {
                        switch (row.label) {
                        case StepPhase::Predict: ms[stage_index[VelocityStage]] += row.ms; break;
                        case StepPhase::FinalForces:
                        case StepPhase::Forces: ms[stage_index[Forces]] += row.ms; break;
                        case StepPhase::Viscosity: ms[stage_index[ViscosityStage]] += row.ms; break;
                        case StepPhase::Coupled: ms[stage_index[Coupled]] += row.ms; break;
                        case StepPhase::DiffusePre:
                        case StepPhase::DiffusePost: ms[stage_index[DiffusionStage]] += row.ms; break;
                        case StepPhase::Solve: ms[stage_index[PressureSolve]] += row.ms; break;
                        case StepPhase::Faces:
                        case StepPhase::Rhs:
                        case StepPhase::Correct: ms[stage_index[ProjectionStage]] += row.ms; break;
                        case StepPhase::Field: ms[first_field + row.index] += row.ms; break;
                        case StepPhase::Updates: ms[stage_index[Sources]] += row.ms; break;
                        case StepPhase::Map: throw std::logic_error("Unbound map group");
                        }
                    }
                };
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
            if (geometry.resolution != std::array{n.x, n.y, n.z} || geometry.origin != std::array<float, 3>{o.x, o.y, o.z} || geometry.extent != std::array<float, 3>{e.x, e.y, e.z} || domain.axes != Advance::axes) return false;
            if (config.time.integration != Advance::integrator || velocity.evolution != Advance::evolution || config.pressure.has_value() != Advance::projected) return false;
            if (velocity.layout != Advance::Velocity::vector_layout || velocity.storage != Advance::Velocity::layout || velocity.packed != Advance::Velocity::is_packed) return false;
            if (velocity.precision != precision<typename Advance::Faces::X>) return false;
            if constexpr (Advance::projected) {
                const auto& pressure = *config.pressure;
                if constexpr (!Advance::mac)
                    if (velocity.transfer != Advance::PressureType::order) return false;
                if (pressure.stencil != Advance::PressureType::Operator::stencil || Advance::fixed == bool(pressure.iteration && pressure.iteration->tolerance)) return false;
                if (std::holds_alternative<float>(pressure.coefficient) != std::same_as<typename Advance::PressureType::Operator::Beta, float>) return false;
                if (std::holds_alternative<FaceCoefficients>(pressure.coefficient) == Advance::PressureType::Operator::constant_coefficient) return false;
            }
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
