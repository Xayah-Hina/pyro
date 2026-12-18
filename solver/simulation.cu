#include "grid/types.cuh"
#include "setup/bind.cuh"
#include "setup/config.cuh"
#include "setup/specializations.cuh"
#include "simulation.cuh"
#include "step.cuh"
#include "step/time_step.cuh"
#include <algorithm>
#include <array>
#include <bit>
#include <cuda/buffer>
#include <cuda/memory_pool>
#include <cuda/stream>
#include <deque>
#include <limits>
#include <optional>
#include <stdexcept>
#include <variant>
#include <vector>

namespace pyro {
    namespace {
        template <typename Advance>
        struct SimulationState {
        private:
            using Cell = Field<typename Advance::Domain, FP32, Location::Cell, Storage::Linear, NoGhost>;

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
                  step(state, flow, cfg.velocity.face_prediction, stream, pool),
                  simulation(stream, uuid, cfg, state.current) {
                setup::initialize(state.velocity(state.current), cfg.velocity.initial, cfg.geometry, stream);
                setup::bind_velocity(step, cfg.velocity, cfg.domain);
                setup::bind_pressure(step, cfg.pressure, coefficients);
                setup::bind_fields(step, cfg, fields);
                setup::bind_forces(step, cfg, fields);
                step.prepare();

                if (limits) {
                    if (std::holds_alternative<MomentumConfig>(cfg.velocity.transport)) clock.template emplace<TimeStep<typename Advance::Faces, true>>(stream, pool);
                    else clock.template emplace<TimeStep<typename Advance::Faces, false>>(stream, pool);
                }
                simulation.fields.reserve(fields.size());
                for (const auto& field : fields)
                    std::visit(
                        [&]<typename Slots>(const Slots& slots) {
                            auto& output = simulation.fields.emplace_back();
                            FieldView view{.lower = Slots::Field::GhostLayers::lower, .site = Slots::Field::location, .precision = setup::precision<typename Slots::Field>, .storage = Slots::Field::layout, .channels = field_channels<typename Slots::Field>};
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
                        },
                        field);

                if (const auto* rate = std::get_if<float>(&cfg.pressure.expansion)) start(*rate);
                else if (const auto* samples = std::get_if<std::vector<float>>(&cfg.pressure.expansion)) {
                    expansion.emplace(stream, pool).upload(*samples, stream);
                    start(expansion->read_view());
                } else start(nullptr);
            }

        private:
            template <typename Target>
            void start(Target target) {
                step.pressure.initialize(state, config.pressure.project_initial, initial_boundary, target);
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
                step.fields.explicit_rates(simulation.time, rates.stage_rate, rates.split_rate);
                const auto faces = state.face[state.current].read_view();
                if (auto* momentum = std::get_if<TimeStep<typename Advance::Faces, true>>(&clock)) return momentum->adaptive(faces, rates, remaining);
                return std::get<TimeStep<typename Advance::Faces, false>>(clock).adaptive(faces, rates, remaining);
            }

            BoundaryValues<float> boundary(double at) const {
                return BoundaryValues<float>::generate([&](int i) { return config.domain.boundaries[i].value.at(at); });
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

        setup::select_step(config, [&]<typename Advance>(const FlowConditions& conditions) {
            SimulationState<Advance> state(config, gpu.uuid, conditions);
            execute(state.simulation);
        });
    }
}
