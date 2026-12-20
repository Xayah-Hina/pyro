#include "solver/core/memory.cuh"
#include "solver/fluid/advection.cuh"
#include "solver/fluid/flow_boundary.cuh"
#include "solver/fluid/force.cuh"
#include "solver/fluid/source.cuh"
#include "solver/fluid/trajectory.cuh"
#include "solver/fluid/types.cuh"
#include "solver/grid/boundary.cuh"
#include "solver/grid/field.cuh"
#include "solver/grid/grid.cuh"
#include "solver/grid/types.cuh"
#include "solver/grid/vector_field.cuh"
#include "solver/numerics/sampling.cuh"
#include "solver/numerics/types.cuh"
#include "solver/simulation.cuh"
#include "solver/step.cuh"
#include "solver/step/field_stage.cuh"
#include "solver/step/pressure_stage.cuh"
#include "solver/step/state.cuh"
#include <cuda/devices>
#include <cuda/memory_pool>
#include <cuda/stream>
#include <cuda_runtime_api.h>
#include <functional>
#include <stdexcept>

namespace pyro {
    namespace {
        using Domain  = Grid<UnitGrid<256, UnitGridOrigin::BaseCenter>>;
        using Scalar  = Field<Domain, FP32, Location::Cell, Storage::Linear, NoGhost>;
        using Trace   = Trajectory<Domain, TraceMethod::Midpoint, 1>;
        using Emitter = ScalarSource<ScalarSourceMode::Add, float, Sphere<Falloff::Smoothstep>>;

        template <typename Velocity>
        void plume(cuda::device_ref device, const std::function<void(Simulation&)>& execute) {
            if (const auto status = cudaSetDevice(device.get()); status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
            cuda::device_memory_pool pool{device};
            cuda::stream stream{device};

            VelocityState<Velocity> state{stream, pool};
            FieldState<Scalar> smoke{stream, pool};
            FieldState<Scalar> temperature{stream, pool};
            state.velocity(state.current).fill(float3{}, stream);
            smoke[state.current].fill(0.f, stream);
            temperature[state.current].fill(0.f, stream);

            constexpr FlowFace open{FlowCondition::PressureDirichlet};
            constexpr FlowFace floor{FlowCondition::SlipWall};
            constexpr FlowConditions conditions{open, open, floor, open, open, open};
            Step<VelocityState<Velocity>, Integration::Euler, MGPCG<6, double>> step{state, conditions, {.iterations = 6}, InitialGuess::Existing, stream, pool};
            step.velocity.template use_advection<Advection<AdvectionMethod::SemiLagrangian, Filter::Trilinear, Limiter::None, 2>, Trace>();

            step.fields.template use_advection<Advection<AdvectionMethod::BFECC, Filter::CatmullRom, Limiter::Revert, 2>, Trace, CarrierTime::New>(smoke);
            step.fields.template use_advection<Advection<AdvectionMethod::MacCormack, Filter::Trilinear, Limiter::Clamp, 2>, Trace, CarrierTime::New>(temperature);

            constexpr Sphere<Falloff::Smoothstep> source{{0.f, .1f, 0.f}, .065f, .02f};
            step.fields.add_update(smoke, Dissipation::half_life(4.f), Emitter{1.f, source});
            step.fields.add_update(temperature, Dissipation::half_life(1.f), Emitter{350.f, source});

            const auto buoyancy = step.forces.buoyancy(Buoyancy<BuoyancyMode::Combined, ForceDirection::Y>{.025f, .12f}, smoke, temperature);
            step.forces.add(buoyancy, Confinement<VorticityStorage::Cached>{2.f});

            step.prepare();
            constexpr BoundaryValues<float> boundary{};
            step.initialize(boundary, nullptr);
            Simulation::run(step, smoke, 240u, 1.f / 240.f, boundary, nullptr, execute);
        }
    }

    void run_plume_mac(cuda::device_ref device, const std::function<void(Simulation&)>& execute) {
        using Faces = VectorField<Domain, FP32, VectorLayout::MAC, Storage::Linear, NoGhost>;
        plume<Faces>(device, execute);
    }

    void run_plume_cell_vertex(cuda::device_ref device, const std::function<void(Simulation&)>& execute) {
        using Cells = VectorField<Domain, FP32x4, VectorLayout::Cell, Storage::Linear, NoGhost>;
        plume<Cells>(device, execute);
    }
}
