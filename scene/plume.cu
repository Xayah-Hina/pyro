#include "solver/fluid/buoyancy.cuh"
#include "solver/fluid/confinement.cuh"
#include "solver/fluid/source.cuh"
#include "solver/grid/presets.cuh"
#include "solver/numerics/types.cuh"
#include "solver/simulation.cuh"
#include "solver/step.cuh"
#include <cuda/devices>
#include <cuda/memory_pool>
#include <cuda/stream>
#include <functional>
#include <stdexcept>

namespace pyro {
    namespace {
        using Domain = Grid<CenteredUnitGrid<256>>;
        using Faces  = VectorField<Domain, FP32, VectorLayout::MAC, Storage::Linear, NoGhost>;
        using Scalar = Field<Domain, FP32, Location::Cell, Storage::Linear, NoGhost>;
        using Trace  = Trajectory<Domain, TraceMethod::Midpoint, 1>;

        using Emitter = ScalarSource<SourceMode::Add, Sphere<Falloff::Smoothstep>, float>;

        using Krylov64    = Krylov<Domain, double, 256, 4096, Location::Cell>;
        using Multigrid64 = Multigrid<Domain, 6, IntergridMethod::Trilinear, RelaxationMethod::WeightedJacobi, void, double, ColorMapping::CompactX>;
        using MGPCG       = KrylovIteration<LinearMethod::MGPCG, Krylov64, Multigrid64, FixedBudget, MultigridProjection::Fused>;
        using Solver      = Step<MacState<Faces>, Integration::Euler, PressureStage<MGPCG>>;
    }

    void run_plume(cuda::device_ref device, const std::function<void(Simulation&)>& execute) {
        if (const auto status = cudaSetDevice(device.get()); status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
        cuda::device_memory_pool pool{device};
        cuda::stream stream{device};

        MacState<Faces> state{stream, pool};
        FieldState<Scalar, false> smoke{stream, pool};
        FieldState<Scalar, false> temperature{stream, pool};
        state.velocity(state.current).fill(float3{}, stream);
        smoke[state.current].fill(0.f, stream);
        temperature[state.current].fill(0.f, stream);

        constexpr FlowFace open{FlowCondition::PressureDirichlet};
        constexpr FlowFace floor{FlowCondition::SlipWall};
        constexpr FlowConditions conditions{open, open, floor, open, open, open};
        Solver step{state, conditions, stream, pool};
        step.velocity.use_advection<Advection<AdvectionMethod::SemiLagrangian, Filter::Trilinear, Limiter::None, 2>, Trace, Filter::Trilinear>();

        const auto& bc = step.pressure.projection.boundary.pressure;
        constexpr Multigrid64::Smoothing smoothing{2, 32, 2.f / 3.f};
        step.pressure.configure(MGPCG{Multigrid64{bc, smoothing}, {6}}, InitialGuess::Existing);

        step.fields.use_advection<Advection<AdvectionMethod::BFECC, Filter::CatmullRom, Limiter::Revert, 2>, Trace, Filter::Trilinear, CarrierTime::New>(smoke, smoke.exterior);
        step.fields.use_advection<Advection<AdvectionMethod::MacCormack, Filter::Trilinear, Limiter::Clamp, 2>, Trace, Filter::Trilinear, CarrierTime::New>(temperature, temperature.exterior);

        constexpr Sphere<Falloff::Smoothstep> source{{0.f, .1f, 0.f}, .065f, .02f};
        step.fields.add_update(smoke, Dissipation::half_life(4.f), Emitter{source, 1.f});
        step.fields.add_update(temperature, Dissipation::half_life(1.f), Emitter{source, 350.f});

        const auto buoyancy = step.forces.buoyancy(Buoyancy<BuoyancyMode::Combined, ForceDirection::Y>{.025f, .12f}, smoke, temperature);
        step.forces.add(false, buoyancy, Confinement<VorticityStorage::Cached>{2.f});

        step.prepare();
        constexpr BoundaryValues<float> boundary{};
        step.pressure.initialize(state, true, boundary, nullptr);
        Simulation::run(step, smoke, 240u, 1.f / 240.f, boundary, nullptr, execute);
    }
}
