#include "../fluid/buoyancy.cuh"
#include "../fluid/confinement.cuh"
#include "../fluid/step.cuh"
#include "../grid/presets.cuh"
#include "simulation.cuh"
#include <cstring>
#include <variant>

namespace pyro {
    namespace {
        template <typename Bind>
        void bind_transport(Transport scheme, Bind bind) {
            const auto match = [&]<AdvectionMethod method, Filter filter, Limiter limiter> {
                if (scheme != Transport{method, filter, limiter}) return false;
                bind.template operator()<Advection<method, filter, limiter, 2>, method == AdvectionMethod::BFECC>();
                return true;
            };
            if (match.template operator()<AdvectionMethod::SemiLagrangian, Filter::Trilinear, Limiter::None>()) return;
            if (match.template operator()<AdvectionMethod::MacCormack, Filter::Trilinear, Limiter::Clamp>()) return;
            if (match.template operator()<AdvectionMethod::BFECC, Filter::CatmullRom, Limiter::Revert>()) return;
            if (match.template operator()<AdvectionMethod::BFECC, Filter::Trilinear, Limiter::Clamp>()) return;
            throw std::runtime_error("Unsupported advection/filter/limiter combination");
        }

        template <typename Domain, int levels>
        using Hierarchy = Multigrid<Domain, PeriodicAxes::None, levels, IntergridMethod::Trilinear, RelaxationMethod::WeightedJacobi, void, double, ColorMapping::CompactX>;

        template <typename Domain, PeriodicAxes axes, typename MG>
        struct SimulationState {
            static constexpr bool periodic = axes == PeriodicAxes::XYZ;
            using Faces                    = VectorField<Domain, FP32, VectorLayout::MAC, Storage::Linear, axes, NoGhost>;
            using Scalar                   = Field<Domain, FP32, Location::Cell, Storage::Linear, axes, NoGhost>;
            using Matrix                   = PoissonOperator<Domain, axes, PoissonStencil::Second, void>;
            using Trace                    = Trajectory<Domain, TraceMethod::Midpoint, 1>;
            using Pressure                 = PressureStage<Matrix, 2, StepControl::Fixed, Scalar>;
            using Lift                     = Buoyancy<BuoyancyMode::Combined, ForceDirection::Y, 2>;

            struct ScalarState {
                Scalar slots[2];
                std::optional<Dissipation> decay;
                std::vector<ScalarSource<SourceMode::Add, Sphere<Falloff::Smoothstep>, float>> sources;

                ScalarState(cuda::stream_ref stream, cuda::device_memory_pool& pool)
                    : slots{{stream, pool}, {stream, pool}} {}
            };

            cuda::device_memory_pool pool{cuda::device_ref{0}};
            cuda::stream stream{cuda::device_ref{0}};
            MacState<Faces> state{stream, pool};
            std::vector<ScalarState> fields;
            BoundaryValues<float> ambient{}, values;
            BoundaryValues<float3> exterior{};
            Lift buoyancy{};
            std::optional<decltype(buoyancy.bind(std::declval<Scalar (&)[2]>(), std::declval<Scalar (&)[2]>()))> lift;
            Confinement<VorticityStorage::Cached> confinement{};
            std::conditional_t<periodic, std::monostate, std::optional<MG>> mg;
            std::optional<decltype(cuda::make_pinned_buffer<ExecutionStatus>(stream, 1, cuda::no_init))> readback;
            std::optional<Timing<StepPhase>> timing;
            std::optional<Timing<Metrics::Stage>> frame;
            Step<MacState<Faces>, Pressure, Integration::Euler> step;
            Simulation simulation{stream.get()};
            const float dt;

            SimulationState(const SimulationConfig& config, const cudaUUID_t& uuid, const FlowConditions& conditions, bool profile)
                : step(state, conditions, stream, pool),
                  dt(config.dt) {
                std::memcpy(simulation.uuid.data(), uuid.bytes, simulation.uuid.size());
                auto& active = simulation.metrics.active;
                active.set(Metrics::Simulation);
                active.set(Metrics::Velocity);
                active.set(Metrics::Pressure);
                active.set(Metrics::Projection);

                const auto& v    = config.domain.values;
                values           = {v[0], v[1], v[2], v[3], v[4], v[5]};
                const auto clear = [this](auto& field) {
                    const auto status = cudaMemsetAsync(field.storage.buffer.data(), 0, field.storage.byte_count, stream.get());
                    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
                };
                clear(state.face[0].x);
                clear(state.face[0].y);
                clear(state.face[0].z);
                fields.reserve(config.fields.size());
                simulation.fields.reserve(config.fields.size());
                for (const auto& spec : config.fields) {
                    auto& field = fields.emplace_back(stream, pool);
                    clear(field.slots[0]);
                    if (spec.half_life) field.decay = Dissipation::half_life(*spec.half_life);
                    simulation.fields.push_back({field.slots[0].read_view().memory.data, field.slots[1].read_view().memory.data});
                }
                for (const auto& source : config.emitters) {
                    const auto& p = source.center;
                    fields[source.field].sources.push_back({{{p[0], p[1], p[2]}, source.radius, source.width}, source.rate});
                }

                bind_transport(config.velocity, [this]<typename Op, bool reuse> {
                    if constexpr (periodic) step.template bind_velocity<Op, Trace, Filter::Trilinear, reuse>();
                    else step.template bind_velocity<Op, Trace, Filter::Trilinear, reuse>(exterior);
                });
                if (config.buoyancy) {
                    const auto& b         = *config.buoyancy;
                    buoyancy.heat_lift    = b.heat_lift;
                    buoyancy.smoke_weight = b.smoke_weight;
                    lift.emplace(buoyancy.bind(fields[b.smoke].slots, fields[b.temperature].slots));
                }
                if (config.confinement) confinement.strength = *config.confinement;
                if (confinement.strength != 0.f) {
                    if (lift) step.add_force(*lift, confinement);
                    else step.add_force(confinement);
                } else if (lift) step.add_force(*lift);
                active.set(Metrics::Forces, lift.has_value() || confinement.strength != 0.f);

                if constexpr (periodic) step.bind_fft(Matrix{BoundaryConditions{}});
                else {
                    using Solver = Krylov<Domain, axes, double, 256, 4096, Location::Cell>;
                    const FixedBudget budget{config.pressure.iterations};
                    const auto& pressure = step.pressure.projection.boundary.pressure;
                    if (config.pressure.method == PressureMethod::Mgpcg) {
                        mg.emplace(pressure, typename MG::Smoothing{});
                        step.template bind_krylov<KrylovMethod::MGPCG, InitialGuess::Existing, Solver, MultigridProjection::Fused>(*mg, budget, nullptr);
                    } else {
                        const Matrix matrix(pressure);
                        if (config.pressure.method == PressureMethod::Cg) step.template bind_krylov<KrylovMethod::CG, InitialGuess::Existing, Solver, MultigridProjection::Fused>(matrix, budget, nullptr);
                        else step.template bind_krylov<KrylovMethod::DiagonalPCG, InitialGuess::Existing, Solver, MultigridProjection::Fused>(matrix, budget, nullptr);
                    }
                }

                for (std::size_t i = 0; i < fields.size(); ++i) {
                    auto& field = fields[i];
                    bind_transport(config.fields[i].transport, [this, &field]<typename Op, bool reuse> {
                        if constexpr (periodic) step.template add_field<Op, Trace, Filter::Trilinear, CarrierTime::New, reuse>(field.slots);
                        else step.template add_field<Op, Trace, Filter::Trilinear, CarrierTime::New, reuse>(field.slots, ambient);
                    });
                    if (field.decay || !field.sources.empty()) active.set(Metrics::Sources);
                    if (field.decay && field.sources.size() == 1) step.add_update(field.slots, *field.decay, field.sources.front());
                    else {
                        if (field.decay) step.add_update(field.slots, *field.decay);
                        for (auto& source : field.sources) step.add_update(field.slots, source);
                    }
                }

                step.prepare();
                step.template project_initial<InitialGuess::Zero>(values, nullptr);
                if constexpr (!periodic) readback.emplace(cuda::make_pinned_buffer<ExecutionStatus>(stream, 1, cuda::no_init));
                if (profile) {
                    timing.emplace(stream, static_cast<int>(fields.size()) + 8);
                    frame.emplace(stream, 1);
                    step.timing = &*timing;
                    simulation.metrics.ms.resize(Metrics::Field + fields.size());
                }
                simulation.advance = [this](unsigned steps) {
                    if (frame) {
                        frame->reset();
                        timing->reset();
                    }
                    const int total = frame ? frame->begin(Metrics::Simulation, 0) : -1;
                    for (unsigned i = 0; i < steps; ++i) step.advance_async(dt, values, nullptr);
                    if (frame) frame->end(total);
                    if constexpr (!periodic) step.copy_status_async(*readback->data());
                    simulation.current      = state.current;
                    simulation.metrics.step = step.submitted;
                    simulation.metrics.time = double(step.submitted) * dt;
                };
                simulation.check = [this] {
                    stream.sync();
                    if constexpr (!periodic) readback->data()->raise();
                };
                if (!profile) return;
                simulation.collect = [this] {
                    auto& ms = simulation.metrics.ms;
                    std::fill(ms.begin(), ms.end(), 0.f);
                    frame->collect(false);
                    timing->collect(false);
                    ms[Metrics::Simulation] = frame->records.front().ms;
                    for (const auto& row : timing->records) {
                        switch (row.label) {
                        case StepPhase::Predict: ms[Metrics::Velocity] += row.ms; break;
                        case StepPhase::Forces: ms[Metrics::Forces] += row.ms; break;
                        case StepPhase::Solve: ms[Metrics::Pressure] += row.ms; break;
                        case StepPhase::Faces:
                        case StepPhase::Rhs:
                        case StepPhase::Correct: ms[Metrics::Projection] += row.ms; break;
                        case StepPhase::Field: ms[Metrics::Field + row.index] += row.ms; break;
                        case StepPhase::Updates: ms[Metrics::Sources] += row.ms; break;
                        default: throw std::logic_error("Unmapped timing stage");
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
        const auto& domain = config.domain;
        const auto launch  = [&]<typename Preset, PeriodicAxes axes, int levels> {
            using Domain     = Grid<Preset>;
            constexpr auto o = Domain::origin;
            constexpr auto e = Domain::physical_extent;
            if (domain.origin != std::array{o.x, o.y, o.z} || domain.extent != std::array{e.x, e.y, e.z}) throw std::runtime_error("Unsupported grid origin or extent");
            FlowConditions conditions{};
            if constexpr (axes != PeriodicAxes::XYZ) {
                const auto face = [&](int i) -> FlowFace {
                    if (domain.boundaries[i] == BoundaryKind::PressureDirichlet) return {FlowCondition::PressureDirichlet};
                    if (domain.boundaries[i] == BoundaryKind::NormalVelocity) return {FlowCondition::NormalVelocity};
                    return {FlowCondition::SlipWall};
                };
                conditions = {face(0), face(1), face(2), face(3), face(4), face(5)};
            }
            if constexpr (axes == PeriodicAxes::XYZ) {
                SimulationState<Domain, axes, void> state(config, gpu.uuid, conditions, profile);
                execute(state.simulation);
            } else {
                SimulationState<Domain, axes, Hierarchy<Domain, levels>> state(config, gpu.uuid, conditions, profile);
                execute(state.simulation);
            }
        };
        const auto [x, y, z] = domain.resolution;
        if (x == y && y == z) {
            if (domain.periodic) {
                if (x == 128) return launch.template operator()<UnitGrid<128>, PeriodicAxes::XYZ, 0>();
                if (x == 256) return launch.template operator()<UnitGrid<256>, PeriodicAxes::XYZ, 0>();
                if (x == 512) return launch.template operator()<UnitGrid<512>, PeriodicAxes::XYZ, 0>();
            } else {
                if (x == 256) return launch.template operator()<CenteredUnitGrid<256>, PeriodicAxes::None, 6>();
                if (x == 512) return launch.template operator()<CenteredUnitGrid<512>, PeriodicAxes::None, 7>();
            }
        }
        throw std::runtime_error("Unsupported grid: " + std::to_string(x) + "x" + std::to_string(y) + "x" + std::to_string(z));
    }
}
