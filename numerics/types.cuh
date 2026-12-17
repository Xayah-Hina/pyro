#ifndef PYRO_NUMERICS_TYPES_CUH
#define PYRO_NUMERICS_TYPES_CUH

namespace pyro {
    enum struct Reconstruction : unsigned char { Upwind, Central, Muscl, Ppm, Weno5JS, Weno5Z };
    enum struct Slope : unsigned char { Unlimited, Minmod, Mc, VanLeer, Superbee };
    enum struct PoissonStencil : unsigned char { Second, DivGrad4, Laplacian4 };
    enum struct InitialGuess : unsigned char { Zero, Existing };
    enum struct KrylovMethod : unsigned char { CG, DiagonalPCG, CachedDiagonalPCG, MGPCG };
    enum struct TraceMethod : unsigned char { Euler, Midpoint, Heun, Kutta3, RK4 };
    enum struct IntergridMethod : unsigned char { PiecewiseConstant, Trilinear };
    enum struct RelaxationMethod : unsigned char { Jacobi, WeightedJacobi, RedBlackGaussSeidel, RedBlackSOR };
    enum struct Filter : unsigned char { Nearest, Trilinear, CatmullRom, MonotoneCubic };
}
#endif
