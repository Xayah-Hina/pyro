#ifndef PYRO_SOLVER_SETUP_SPECIALIZATIONS_CUH
#define PYRO_SOLVER_SETUP_SPECIALIZATIONS_CUH
#include "config.cuh"
#include "solver/fluid/types.cuh"
#include "solver/grid/presets.cuh"
#include "solver/grid/types.cuh"
#include "solver/numerics/types.cuh"
#include "solver/step.cuh"
#include "solver/step/types.cuh"
#include <tuple>

namespace pyro::compiled {
    struct Source {
        Shape shape;
        Falloff falloff;
        SourceMode mode;
        constexpr bool operator==(const Source&) const = default;
    };

    struct Drive {
        Shape shape;
        Falloff falloff;
        VelocityMode mode;
        constexpr bool operator==(const Drive&) const = default;
    };

    using Domain = Grid<CenteredUnitGrid<256>>;

    using Faces  = VectorField<Domain, FP32, VectorLayout::MAC, Storage::Linear, NoGhost>;
    using Cell   = Field<Domain, FP32, Location::Cell, Storage::Linear, NoGhost>;
    using Matrix = PoissonOperator<Domain, void>;

    using Krylov64    = Krylov<Domain, double, 256, 4096, Location::Cell>;
    using Multigrid64 = Multigrid<Domain, 6, IntergridMethod::Trilinear, RelaxationMethod::WeightedJacobi, void, double, ColorMapping::CompactX>;

    using Pressure = PressureStage<Matrix, KrylovIteration<LinearMethod::CG, Krylov64, Matrix, FixedBudget>, KrylovIteration<LinearMethod::DiagonalPCG, Krylov64, Matrix, FixedBudget>, KrylovIteration<LinearMethod::CachedDiagonalPCG, Krylov64, Matrix, FixedBudget>, MultigridIteration<Multigrid64, FixedBudget>, KrylovIteration<LinearMethod::MGPCG, Krylov64, Multigrid64, FixedBudget, MultigridProjection::Fused>>;

    using MacEuler = Step<MacState<Faces>, Integration::Euler, Pressure>;
    using Steps    = std::tuple<MacEuler>;

    template <typename Advance>
    struct Velocity;

    template <>
    struct Velocity<MacEuler> {
        static constexpr std::array characteristic{CharacteristicConfig{AdvectionMethod::SemiLagrangian, TraceMethod::Midpoint, 1, Filter::Trilinear, Filter::Trilinear, Limiter::None, false, CarrierTime::Old}};
        static constexpr std::array<MomentumConfig, 0> momentum{};
        static constexpr std::array<DiffusionScheme, 0> viscosity{};
    };

    template <typename Advance>
    struct Forces;

    template <>
    struct Forces<MacEuler> {
        static constexpr std::array buoyancy{BuoyancySpec{BuoyancyMode::Combined, ForceDirection::Y}};
        static constexpr std::array<Drive, 0> drives{};
    };

    template <typename Advance>
    struct Fields;

    template <>
    struct Fields<MacEuler> {
        using Storage = std::variant<FieldState<Cell, false>>;
    };

    template <typename Advance, typename Slots>
    struct Transport;

    template <>
    struct Transport<MacEuler, FieldState<Cell, false>> {
        static constexpr std::array characteristic{CharacteristicConfig{AdvectionMethod::BFECC, TraceMethod::Midpoint, 1, Filter::Trilinear, Filter::CatmullRom, Limiter::Revert, false, CarrierTime::New}, CharacteristicConfig{AdvectionMethod::MacCormack, TraceMethod::Midpoint, 1, Filter::Trilinear, Filter::Trilinear, Limiter::Clamp, false, CarrierTime::New}};
        static constexpr std::array<FluxConfig, 0> flux{};
        static constexpr std::array<DiffusionScheme, 0> diffusion{};
        static constexpr std::array sources{Source{Shape::Sphere, Falloff::Smoothstep, SourceMode::Add}};
    };
}
#endif
