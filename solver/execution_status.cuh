#ifndef PYRO_SOLVER_EXECUTION_STATUS_CUH
#define PYRO_SOLVER_EXECUTION_STATUS_CUH
#include "solver/numerics/linear/solve_control.cuh"
#include <cstdint>
#include <stdexcept>
#include <string>

namespace pyro {
    enum struct StepOperation : unsigned char { Pressure, Viscosity, FaceViscosity, Diffusion };

    struct ExecutionStatus {
        SolveStatus status{};
        StepOperation operation{};
        std::uint64_t step{};
        int stage{}, field{}, component{};
        double residual{}, rhs_mean{};

        template <typename Report>
        __host__ __device__ bool record(const Report& report, StepOperation op, std::uint64_t number, int level, int index, int axis) {
            if (!solve_failed(report.status)) return false;
            if (status == SolveStatus::Running) *this = {report.status, op, number, level, index, axis, double(report.true_rms), double(report.rhs_mean)};
            return true;
        }

        void raise() const {
            if (status == SolveStatus::Running) return;
            constexpr const char* names[]{"Pressure", "Viscosity", "Face viscosity", "Diffusion"};
            const auto reason = status == SolveStatus::Breakdown ? "Breakdown" : "IncompatibleRhs";
            throw std::runtime_error(std::string(names[int(operation)]) + " " + reason + " at step " + std::to_string(step) + ", stage " + std::to_string(stage) + ", field " + std::to_string(field) + ", component " + std::to_string(component) + ", RMS " + std::to_string(residual) + ", RHS mean " + std::to_string(rhs_mean));
        }
    };

    namespace detail {
        template <typename Report>
        __global__ void record_diffusion(ExecutionStatus* first, const Report* reports, int count, StepOperation op, std::uint64_t step, int stage, int field) {
            for (int i = 0; i < count; ++i)
                if (first->record(reports[i], op, step, stage, field, i)) return;
        }

        template <typename Report>
        struct StepStatus {
            const Report* report;
            ExecutionStatus* first;
            std::uint64_t step;
            int stage;

            __device__ bool failed() const {
                if (!solve_failed(report->status)) return false;
                if (!(blockIdx.x | blockIdx.y | blockIdx.z | threadIdx.x | threadIdx.y | threadIdx.z)) first->record(*report, StepOperation::Pressure, step, stage, 0, 0);
                return true;
            }
        };
    }
}
#endif
