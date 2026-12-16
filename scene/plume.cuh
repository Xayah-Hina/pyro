#ifndef PYRO_SCENE_PLUME_CUH
#define PYRO_SCENE_PLUME_CUH
#include "../fluid/buoyancy.cuh"
#include "../fluid/confinement.cuh"
#include "../fluid/step.cuh"
#include "quantity.cuh"
#include <array>
#include <cuda/memory_pool>
#include <cuda/stream>
#include <stdexcept>
#include <type_traits>

namespace pyro::scene {
    template <int size>
    struct Plume {
        struct Preset {
            static constexpr int3 resolution{size, size, size};
            static constexpr float3 origin{-.5f, 0.f, -.5f};
            static constexpr float3 spacing{1.f / size, 1.f / size, 1.f / size};
        };

        static constexpr unsigned default_steps = 240;
        static constexpr float dt               = 1.f / 240.f;
        static constexpr int iterations         = 6;
        static constexpr float heat_lift = .025f, smoke_weight = .12f, confinement = 2.f;
        static constexpr float smoke_rate = 1.f, heating_rate = 350.f;
        static constexpr float smoke_half_life = 4.f, cooling_half_life = 1.f;
        static constexpr auto axes = PeriodicAxes::None;
        static constexpr FlowConditions conditions{.x_low = {FlowCondition::PressureDirichlet}, .x_high = {FlowCondition::PressureDirichlet}, .y_low = {FlowCondition::SlipWall}, .y_high = {FlowCondition::PressureDirichlet}, .z_low = {FlowCondition::PressureDirichlet}, .z_high = {FlowCondition::PressureDirichlet}};

        using Domain = Grid<Preset>;
        using Scalar = Field<Domain, FP32, Location::Cell, Storage::Linear, axes, NoGhost>;

        template <typename Action>
        static void run(Action&& execute) {
            const cuda::device_ref device{0};
            cuda::device_memory_pool pool{device};
            cuda::stream stream{device};

            MacState<VectorField<Domain, FP32, VectorLayout::MAC, Storage::Linear, axes, NoGhost>> state(stream, pool);
            Scalar smoke[2]{{stream, pool}, {stream, pool}};
            Scalar temperature[2]{{stream, pool}, {stream, pool}};

            const auto clear = [&](auto& field) {
                const auto error = cudaMemsetAsync(field.storage.buffer.data(), 0, field.storage.byte_count, stream.get());
                if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
            };
            clear(state.face[0].x);
            clear(state.face[0].y);
            clear(state.face[0].z);
            clear(smoke[0]);
            clear(temperature[0]);

            const BoundaryValues<float> values{};
            const BoundaryValues<float> ambient{};
            const BoundaryValues<float3> exterior{};

            using Shape = Sphere<Falloff::Smoothstep>;
            const Shape emitter{{0.f, .10f, 0.f}, .065f, .02f};
            const ScalarSource<SourceMode::Add, Shape, float> emission{emitter, smoke_rate};
            const ScalarSource<SourceMode::Add, Shape, float> heating{emitter, heating_rate};
            const auto decay   = Dissipation::half_life(smoke_half_life);
            const auto cooling = Dissipation::half_life(cooling_half_life);

            const Buoyancy<BuoyancyMode::Combined, ForceDirection::Y, 2> buoyancy{heat_lift, smoke_weight};
            const auto lift = buoyancy.bind(smoke, temperature);
            const Confinement<VorticityStorage::Cached> cached{confinement};

            const Multigrid<Domain, axes, size == 256 ? 6 : 7, IntergridMethod::Trilinear, RelaxationMethod::WeightedJacobi, void, double, ColorMapping::CompactX> mg(ProjectionBoundary<axes>(conditions).pressure, {});
            Step<decltype(state), std::remove_cv_t<decltype(mg.op)>, 2, StepControl::Fixed, Scalar, Integration::Euler> step(state, conditions, stream, pool);

            using Trace = Trajectory<Domain, TraceMethod::Midpoint, 1>;
            step.template bind_velocity<Advection<AdvectionMethod::SemiLagrangian, Filter::Trilinear, Limiter::None, 2>, Trace, Filter::Trilinear, false>(exterior);
            step.add_force(lift, cached);
            step.template bind_krylov<KrylovMethod::MGPCG, InitialGuess::Existing, Krylov<Domain, axes, double, 256, 4096, Location::Cell>, MultigridProjection::Fused>(mg, FixedBudget{iterations}, nullptr);

            std::array<Quantity, 2> fields{};
            fields[step.template add_field<Advection<AdvectionMethod::BFECC, Filter::CatmullRom, Limiter::Revert, 2>, Trace, Filter::Trilinear, CarrierTime::New, true>(smoke, ambient)]           = Quantity::Smoke;
            fields[step.template add_field<Advection<AdvectionMethod::MacCormack, Filter::Trilinear, Limiter::Clamp, 2>, Trace, Filter::Trilinear, CarrierTime::New, false>(temperature, ambient)] = Quantity::Temperature;
            step.add_update(smoke, decay, emission);
            step.add_update(temperature, cooling, heating);

            step.prepare();
            step.template project_initial<InitialGuess::Zero>(values, nullptr);

            execute(
                stream, fields,
                [&](unsigned steps, Timing<StepPhase>* timing) {
                    step.timing = timing;
                    for (unsigned i = 0; i < steps; ++i) step.advance_async(dt, {}, nullptr);
                    return smoke[step.state.current].read_view();
                },
                [&] { step.check(); });
        }
    };
}
#endif
