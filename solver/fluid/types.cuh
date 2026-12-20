#ifndef PYRO_SOLVER_FLUID_TYPES_CUH
#define PYRO_SOLVER_FLUID_TYPES_CUH

namespace pyro {
    enum struct GridArrangement : unsigned char { MAC, CellFace, CellVertex };
    enum struct FlowCondition : unsigned char { SlipWall, NormalVelocity, PressureDirichlet, PressureNeumann, PressureRobin };
    enum struct Integration : unsigned char { Euler, Midpoint, SspRK2, SspRK3 };
}
#endif
