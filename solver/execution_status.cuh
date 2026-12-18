#ifndef PYRO_SOLVER_EXECUTION_STATUS_CUH
#define PYRO_SOLVER_EXECUTION_STATUS_CUH
#include "solver/numerics/linear/solve_control.cuh"
#include <cstdint>
#include <cuda/algorithm>
#include <cuda/buffer>
#include <cuda/launch>
#include <cuda/memory_pool>
#include <cuda/std/span>
#include <cuda/stream>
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
                if (cuda::gpu_thread.rank(cuda::grid) == 0) first->record(*report, StepOperation::Pressure, step, stage, 0, 0);
                return true;
            }
        };
    }

    struct StepExecution {
        cuda::stream_ref stream;
        cuda::device_memory_pool& pool;
        cuda::device_buffer<std::byte> scratch, diffusion;
        cuda::device_buffer<ExecutionStatus> failures;
        ExecutionStatus failure{};
        std::uint64_t submitted{};
        bool checked{};

        StepExecution(cuda::stream_ref stream, cuda::device_memory_pool& pool)
            : stream(stream),
              pool(pool),
              scratch(stream, pool.as_ref()),
              diffusion(stream, pool.as_ref()),
              failures(stream, pool.as_ref()) {}

        void prepare(std::size_t bytes, std::size_t reports, bool fixed) {
            if (bytes) scratch = cuda::make_buffer<std::byte>(stream, pool.as_ref(), bytes, cuda::no_init);
            if (reports) diffusion = cuda::make_buffer<std::byte>(stream, pool.as_ref(), reports, cuda::no_init);
            if (fixed || reports) {
                failures = cuda::make_buffer<ExecutionStatus>(stream, pool.as_ref(), 1, cuda::no_init);
                cuda::fill_bytes(stream, failures, 0);
            }
        }

        template <typename Report>
        void record_diffusion(StepOperation operation, int stage, int field) {
            const int count     = operation == StepOperation::Diffusion ? 1 : 3;
            const auto* records = reinterpret_cast<const Report*>(diffusion.data());
            cuda::launch(stream, cuda::distribute<1>(1), detail::record_diffusion<Report>, failures.data(), records, count, operation, submitted + 1, stage, field);
            if (checked) check();
        }

        void copy_status_async(ExecutionStatus& result) const {
            failure.raise();
            if (!failures.size()) {
                result = failure;
                return;
            }
            cuda::copy_bytes(stream, failures, cuda::std::span{&result, 1}, {.src_access_order = cuda::source_access_order::stream});
        }

        void check() {
            copy_status_async(failure);
            stream.sync();
            failure.raise();
        }
    };
}
#endif
