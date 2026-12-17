#ifndef PYRO_SOLVER_FLUID_TYPES_CUH
#define PYRO_SOLVER_FLUID_TYPES_CUH

namespace pyro {
    enum struct FlowCondition : unsigned char { SlipWall, NormalVelocity, PressureDirichlet, PressureNeumann, PressureRobin };
    enum struct VelocityMode : unsigned char { Acceleration, Target, Set };
    enum struct ForceDirection : unsigned char { X, Y, Z, Vector };
    enum struct BuoyancyMode : unsigned char { Temperature, Smoke, Combined };
    enum struct Integration : unsigned char { Euler, Midpoint, SspRK2, SspRK3 };
    enum struct Splitting : unsigned char { Lie, Strang };
    enum struct DiffusionMethod : unsigned char { Explicit, BackwardEuler, CrankNicolson };
    enum struct FluxLimit : unsigned char { None, Positive, Bounded };
    enum struct Convection : unsigned char { Conservative, Advective, Skew };
    enum struct CarrierTime : unsigned char { Old, New, Interpolated, Midpoint };
    enum struct Prediction { Reconstruct, Incremental, Independent };
    enum struct StepControl : unsigned char { Fixed, Tolerance };
    enum struct Falloff : unsigned char { Hard, Linear, Smoothstep };
    enum struct SourceMode : unsigned char { Add, Replace, Maximum, Minimum, Relax, Multiply };
    enum struct TraceMethod : unsigned char { Euler, Midpoint, Heun, Kutta3, RK4 };
    enum struct AdvectionMethod : unsigned char { SemiLagrangian, MacCormack, BFECC };
    enum struct Limiter : unsigned char { None, Clamp, Revert };
}
#endif
