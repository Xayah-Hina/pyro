#ifndef PYRO_SOLVER_SPECIALIZATIONS_CUH
#define PYRO_SOLVER_SPECIALIZATIONS_CUH
#include "../fluid/step.cuh"
#include "../grid/presets.cuh"
#include "config.cuh"
#include <tuple>

namespace pyro::compiled {
    enum struct PressureMethod { Multigrid, CG, DiagonalPCG, CachedDiagonalPCG, MGPCG };

    struct PressureSolver {
        PressureMethod method;
        Precision reduction;
        InitialGuess guess;
        int levels;
        IntergridMethod interpolation;
        RelaxationMethod smoother;
        Precision inner;
        constexpr bool operator==(const PressureSolver&) const = default;
    };

    struct DiffusionScheme {
        DiffusionMethod method;
        KrylovMethod solver;
        Precision reduction;
        bool staged;
        Splitting splitting;
        constexpr bool operator==(const DiffusionScheme&) const = default;
    };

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
        bool discrete;
        constexpr bool operator==(const Drive&) const = default;
    };

    using Domain = Grid<CenteredUnitGrid<256>>;

    using Faces    = VectorField<Domain, FP32, VectorLayout::MAC, Storage::Linear, NoGhost>;
    using Cell     = Field<Domain, FP32, Location::Cell, Storage::Linear, NoGhost>;
    using Matrix   = PoissonOperator<Domain, void>;
    using MacEuler = Step<MacState<Faces>, PressureStage<Matrix, StepControl::Fixed, Cell>, Integration::Euler>;

    using Steps = std::tuple<MacEuler>;

    template <typename Operator>
    struct Pressure;

    template <>
    struct Pressure<Matrix> {
        static constexpr std::array solvers{
            PressureSolver{.method = PressureMethod::CG, .reduction = Precision::Double, .guess = InitialGuess::Existing},
            PressureSolver{.method = PressureMethod::DiagonalPCG, .reduction = Precision::Double, .guess = InitialGuess::Existing},
            PressureSolver{.method = PressureMethod::CachedDiagonalPCG, .reduction = Precision::Double, .guess = InitialGuess::Existing},
            PressureSolver{.method = PressureMethod::Multigrid, .reduction = Precision::Double, .guess = InitialGuess::Existing, .levels = 6, .interpolation = IntergridMethod::Trilinear, .smoother = RelaxationMethod::WeightedJacobi, .inner = Precision::Double},
            PressureSolver{.method = PressureMethod::MGPCG, .reduction = Precision::Double, .guess = InitialGuess::Existing, .levels = 6, .interpolation = IntergridMethod::Trilinear, .smoother = RelaxationMethod::WeightedJacobi, .inner = Precision::Double},
        };
    };

    template <typename Advance>
    struct Velocity;

    template <>
    struct Velocity<MacEuler> {
        static constexpr std::array characteristic{CharacteristicConfig{AdvectionMethod::SemiLagrangian, TraceMethod::Midpoint, 1, Filter::Trilinear, Filter::Trilinear, Limiter::None, false, CarrierTime::Old}};
        static constexpr std::array<MomentumConfig, 0> momentum{};
        static constexpr std::array<DiffusionScheme, 0> viscosity{};
        static constexpr std::array buoyancy{BuoyancySpec{BuoyancyMode::Combined, ForceDirection::Y}};
        static constexpr std::array<Drive, 0> drives{};
    };

    template <typename Advance>
    struct Fields;

    template <>
    struct Fields<MacEuler> {
        using Types = std::tuple<FieldSlots<Cell, false>>;
    };

    template <typename Advance, typename Slots>
    struct Transport;

    template <>
    struct Transport<MacEuler, FieldSlots<Cell, false>> {
        static constexpr std::array characteristic{CharacteristicConfig{AdvectionMethod::BFECC, TraceMethod::Midpoint, 1, Filter::Trilinear, Filter::CatmullRom, Limiter::Revert, false, CarrierTime::New}, CharacteristicConfig{AdvectionMethod::MacCormack, TraceMethod::Midpoint, 1, Filter::Trilinear, Filter::Trilinear, Limiter::Clamp, false, CarrierTime::New}};
        static constexpr std::array<FluxConfig, 0> flux{};
        static constexpr std::array<DiffusionScheme, 0> diffusion{};
        static constexpr std::array sources{Source{Shape::Sphere, Falloff::Smoothstep, SourceMode::Add}};
    };
}
#endif
