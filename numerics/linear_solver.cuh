#ifndef PYRO_NUMERICS_LINEAR_SOLVER_CUH
#define PYRO_NUMERICS_LINEAR_SOLVER_CUH
#include "types.cuh"
#include <cuda_runtime.h>

namespace pyro {
    enum struct SolveStatus : unsigned char { Running, Converged, BudgetReached, IterationLimit, IncompatibleRhs, Breakdown };

    __host__ __device__ constexpr bool solve_failed(SolveStatus status) { return status == SolveStatus::Breakdown || status == SolveStatus::IncompatibleRhs; }
}
#endif
