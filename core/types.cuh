#ifndef PYRO_CORE_TYPES_CUH
#define PYRO_CORE_TYPES_CUH

namespace pyro {
    enum struct Storage { Linear, Aligned32, Aligned128, Array };
    enum struct Precision { Single, Half, Double };
}
#endif
