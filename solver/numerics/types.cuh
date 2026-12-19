#ifndef PYRO_SOLVER_NUMERICS_TYPES_CUH
#define PYRO_SOLVER_NUMERICS_TYPES_CUH

namespace pyro {
    enum struct Filter : unsigned char { Nearest, Trilinear, CatmullRom, MonotoneCubic };
    enum struct Reconstruction : unsigned char { Upwind, Central, Muscl, Ppm, Weno5JS, Weno5Z };
    enum struct Slope : unsigned char { Unlimited, Minmod, Mc, VanLeer, Superbee };

    enum struct InitialGuess : unsigned char { Zero, Existing };
    enum struct SolveStatus : unsigned char { Success, IncompatibleRhs, Breakdown };
    enum struct LinearMethod : unsigned char { CG, DiagonalPCG, CachedDiagonalPCG, MGPCG, Multigrid };
    enum struct IntergridMethod : unsigned char { PiecewiseConstant, Trilinear };
    enum struct RelaxationMethod : unsigned char { Jacobi, WeightedJacobi, RedBlackGaussSeidel, RedBlackSOR };
}
#endif
