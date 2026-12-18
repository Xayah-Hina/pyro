#ifndef PYRO_SOLVER_STEP_TYPES_CUH
#define PYRO_SOLVER_STEP_TYPES_CUH

namespace pyro {
    enum struct Submission { Async, Checked };
    enum struct Splitting : unsigned char { Lie, Strang };
    enum struct CarrierTime : unsigned char { Old, New, Interpolated, Midpoint };
    enum struct FacePrediction { Reconstruct, Incremental, Independent };
}
#endif
