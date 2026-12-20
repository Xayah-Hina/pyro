#ifndef PYRO_SOLVER_NUMERICS_TYPES_CUH
#define PYRO_SOLVER_NUMERICS_TYPES_CUH

namespace pyro {
    enum struct InitialGuess : unsigned char { Zero, Existing };
    enum struct SolveStatus : unsigned char { Success, IncompatibleRhs, Breakdown };
    enum struct LinearMethod : unsigned char { CG, DiagonalPCG, CachedDiagonalPCG, MGPCG, Multigrid };
}
#endif
