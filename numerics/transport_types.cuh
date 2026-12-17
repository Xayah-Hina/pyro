#ifndef PYRO_NUMERICS_TRANSPORT_TYPES_CUH
#define PYRO_NUMERICS_TRANSPORT_TYPES_CUH

namespace pyro {
    enum struct Filter : unsigned char { Nearest, Trilinear, CatmullRom, MonotoneCubic };
    enum struct AdvectionMethod : unsigned char { SemiLagrangian, MacCormack, BFECC };
    enum struct Limiter : unsigned char { None, Clamp, Revert };
}
#endif
