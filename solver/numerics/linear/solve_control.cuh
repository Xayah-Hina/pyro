#ifndef PYRO_SOLVER_NUMERICS_LINEAR_SOLVE_CONTROL_CUH
#define PYRO_SOLVER_NUMERICS_LINEAR_SOLVE_CONTROL_CUH
#include <cuda/std/cmath>
#include <cuda_runtime.h>

namespace pyro {
    enum struct SolveStatus : unsigned char { Running, Converged, BudgetReached, IterationLimit, IncompatibleRhs, Breakdown };

    __host__ __device__ constexpr bool solve_failed(SolveStatus status) { return status == SolveStatus::Breakdown || status == SolveStatus::IncompatibleRhs; }

    struct FixedBudget {
        int iterations;
        int restart_interval = 0;
    };

    template <typename T>
    struct Tolerance {
        T absolute;
        T relative;
        int max_iterations;
        int check_interval;
        int restart_interval = 0;
    };

    template <typename T>
    struct SolveReport {
        SolveStatus status;
        T rhs_mean, rhs_rms, initial_rms, true_rms, maximum_absolute;

        __device__ void assess(T threshold, bool singular, bool tolerance, bool last) {
            if (!cuda::std::isfinite(true_rms) || !cuda::std::isfinite(rhs_rms)) status = SolveStatus::Breakdown;
            else if (singular && tolerance && cuda::std::abs(rhs_mean) > threshold) status = SolveStatus::IncompatibleRhs;
            else if (true_rms <= threshold) status = SolveStatus::Converged;
            else if (last) status = tolerance ? SolveStatus::IterationLimit : SolveStatus::BudgetReached;
            else status = SolveStatus::Running;
        }
    };
}
#endif
