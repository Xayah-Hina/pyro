#ifndef PYRO_SCENE_VORTEX_CUH
#define PYRO_SCENE_VORTEX_CUH
#include "../fluid/step.cuh"
#include "../grid/control_volume.cuh"
#include "quantity.cuh"
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cuda/buffer>
#include <cuda/memory_pool>
#include <cuda/stream>
#include <numbers>
#include <type_traits>

namespace pyro::scene {
    enum struct VortexMode { Free, Prescribed, Unprojected };

    struct VortexVelocity {
        __device__ float3 operator()(float3 p) const {
            const float x = p.x - .5f, y = p.y - .5f;
            const float s     = __saturatef((.30f - sqrtf(x * x + y * y)) * 10.f);
            const float omega = 2.f * std::numbers::pi_v<float> * s * s * (3.f - 2.f * s);
            return {-omega * y, omega * x, 0.f};
        }
    };

    struct VortexTracer {
        float cosine = 1.f, sine = 0.f;

        __device__ float operator()(float3 p) const {
            const float x = p.x - .5f, y = p.y - .5f, z = p.z - .5f;
            const float u = cosine * x + sine * y, v = cosine * y - sine * x;
            const float radius   = sqrtf(x * x + y * y);
            const float ring     = fmaxf(fabsf(radius - .141f) - .028f, fabsf(z) - .025f);
            const float slot     = fminf(u, .030f - fabsf(v));
            const float ball     = sqrtf((u - .071f) * (u - .071f) + v * v + z * z) - .021f;
            const float center   = sqrtf(x * x + y * y + z * z) - .018f;
            const float distance = fminf(fmaxf(ring, slot), fminf(ball, center));
            const float s        = __saturatef(.5f - distance * 64.f);
            return s * s * (3.f - 2.f * s);
        }
    };

    template <int size, VortexMode mode>
    struct Vortex {
        struct Preset {
            static constexpr int3 resolution{size, size, size};
            static constexpr float3 origin{};
            static constexpr float3 spacing{1.f / size, 1.f / size, 1.f / size};
        };

        template <Axis axis>
        struct Initialize {
            template <typename Write, typename Function>
            __device__ static void run(int3 p, Write target, Function f) {
                using Lattice    = typename Write::Lattice;
                const auto value = f(Lattice::Domain::template index_to_world<Lattice::location>(p));
                if constexpr (std::same_as<Function, VortexVelocity>) target.store(p, FieldAxis<Lattice, axis>::component(value));
                else target.store(p, value);
            }
        };

        using Domain = Grid<Preset>;
        using Scalar = Field<Domain, FP32, Location::Cell, Storage::Linear, PeriodicAxes::XYZ, NoGhost>;

        static constexpr unsigned period        = 2 * size;
        static constexpr unsigned default_steps = mode == VortexMode::Unprojected ? period / 4 : period;
        static constexpr float dt               = 1.f / period;

        static VortexTracer exact(std::uint64_t steps) {
            const double phase = 2. * std::numbers::pi * (steps % period) / period;
            return {float(std::cos(phase)), float(std::sin(phase))};
        }

        template <typename Action>
        static void run(Action&& execute) {
            const cuda::device_ref device{0};
            cuda::device_memory_pool pool{device};
            cuda::stream stream{device};
            constexpr std::array fields{Quantity::Tracer};

            using Faces = VectorField<Domain, FP32, VectorLayout::MAC, Storage::Linear, PeriodicAxes::XYZ, NoGhost>;
            std::conditional_t<mode == VortexMode::Prescribed, Faces, MacState<Faces>> flow(stream, pool);
            Scalar tracer[2]{{stream, pool}, {stream, pool}};

            auto& initial = [&]() -> Faces& {
                if constexpr (mode == VortexMode::Prescribed) return flow;
                else return flow.face[0];
            }();
            const auto velocity = initial.write_view();
            ControlVolume<typename Faces::X>::template launch<Initialize<Axis::X>>(stream, velocity.x, VortexVelocity{});
            ControlVolume<typename Faces::Y>::template launch<Initialize<Axis::Y>>(stream, velocity.y, VortexVelocity{});
            ControlVolume<typename Faces::Z>::template launch<Initialize<Axis::Z>>(stream, velocity.z, VortexVelocity{});
            ControlVolume<Scalar>::template launch<Initialize<Axis::X>>(stream, tracer[0].write_view(), VortexTracer{});

            using Trace    = Trajectory<Domain, TraceMethod::Midpoint, 1>;
            using Velocity = Advection<AdvectionMethod::SemiLagrangian, Filter::Trilinear, Limiter::None, 2>;
            using Tracer   = Advection<AdvectionMethod::BFECC, Filter::CatmullRom, Limiter::Revert, 2>;

            if constexpr (mode == VortexMode::Free) {
                PoissonOperator<Domain, PeriodicAxes::XYZ, PoissonStencil::Second, void> matrix{BoundaryConditions{}};
                Step<decltype(flow), decltype(matrix), 2, StepControl::Fixed, Scalar, Integration::Euler> step(flow, stream, pool);
                step.template bind_velocity<Velocity, Trace, Filter::Trilinear, false>();
                step.bind_fft(matrix);
                step.template add_field<Tracer, Trace, Filter::Trilinear, CarrierTime::New, true>(tracer);
                step.prepare();
                step.template project_initial<InitialGuess::Zero>({}, nullptr);

                execute(
                    stream, fields,
                    [&](unsigned steps, Timing<StepPhase>* timing) {
                        step.timing = timing;
                        for (unsigned i = 0; i < steps; ++i) step.advance_async(dt, {}, nullptr);
                        return tracer[flow.current].read_view();
                    },
                    [&] { step.check(); });
            } else {
                using Work   = typename Tracer::template Workspace<Scalar, Scalar, true>;
                auto scratch = cuda::make_buffer<std::byte>(stream, pool.as_ref(), Work::byte_count, cuda::no_init);
                Work work(scratch.data());
                int current = 0;

                execute(
                    stream, fields,
                    [&](unsigned steps, Timing<StepPhase>* timing) {
                        for (unsigned i = 0; i < steps; ++i) {
                            auto carrier = initial.read_view();
                            if constexpr (mode == VortexMode::Unprojected) {
                                const int prediction = timing ? timing->begin(StepPhase::Predict, 0) : -1;
                                const auto src       = flow.face[current].read_view();
                                auto& dst            = flow.face[1 - current];
                                Velocity::template apply<Trace, Filter::Trilinear>(src, dst.write_view(), src, dt, stream);
                                carrier = dst.read_view();
                                if (timing) timing->end(prediction);
                            }

                            const int transport = timing ? timing->begin(StepPhase::Field, 0) : -1;
                            Tracer::template apply<Trace, Filter::Trilinear>(tracer[current].read_view(), tracer[1 - current].write_view(), carrier, work, dt, stream);
                            if (timing) timing->end(transport);
                            current = 1 - current;
                        }
                        return tracer[current].read_view();
                    },
                    [&] { stream.sync(); });
            }
        }
    };
}
#endif
