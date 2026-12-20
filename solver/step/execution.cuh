#ifndef PYRO_SOLVER_STEP_EXECUTION_CUH
#define PYRO_SOLVER_STEP_EXECUTION_CUH
#include "solver/numerics/types.cuh"
#include <cstddef>
#include <cstdint>
#include <cuda/algorithm>
#include <cuda/buffer>
#include <cuda/launch>
#include <cuda/memory_pool>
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

        __device__ bool record(SolveStatus result, StepOperation op, std::uint64_t step_number, int stage_index, int field_id, int component_index) {
            if (result == SolveStatus::Success) return false;
            if (status == SolveStatus::Success) *this = {result, op, step_number, stage_index, field_id, component_index};
            return true;
        }

        void raise() const {
            if (status == SolveStatus::Success) return;
            constexpr const char* names[]{"Pressure", "Viscosity", "Face viscosity", "Diffusion"};
            const auto reason = status == SolveStatus::Breakdown ? "Breakdown" : "IncompatibleRhs";
            throw std::runtime_error(std::string(names[int(operation)]) + " " + reason + " at step " + std::to_string(step) + ", stage " + std::to_string(stage) + ", field " + std::to_string(field) + ", component " + std::to_string(component));
        }
    };

    namespace detail {
        static __global__ void record_diffusion(ExecutionStatus* first, const SolveStatus* results, int count, StepOperation op, std::uint64_t step_number, int stage_index, int field_id) {
            for (int i = 0; i < count; ++i)
                if (first->record(results[i], op, step_number, stage_index, field_id, i)) return;
        }

        struct StepStatus {
            SolveStatus* result;
            ExecutionStatus* first;
            std::uint64_t step;
            int stage;

            __device__ bool failed() const {
                if (*result == SolveStatus::Success) return false;
                if (cuda::gpu_thread.rank(cuda::grid) == 0) first->record(*result, StepOperation::Pressure, step, stage, 0, 0);
                return true;
            }
        };
    }

    struct StepExecution {
        cuda::stream_ref stream;
        cuda::device_memory_pool& pool;
        cuda::device_buffer<std::byte> scratch;
        cuda::device_buffer<SolveStatus> results;
        cuda::device_buffer<ExecutionStatus> failures;
        decltype(cuda::make_pinned_buffer<ExecutionStatus>(stream, 1, cuda::no_init)) readback;
        std::uint64_t submitted{};

        StepExecution(cuda::stream_ref stream, cuda::device_memory_pool& pool)
            : stream(stream),
              pool(pool),
              scratch(stream, pool.as_ref()),
              results(stream, pool.as_ref(), 3, cuda::no_init),
              failures(stream, pool.as_ref(), 1, cuda::no_init),
              readback(cuda::make_pinned_buffer<ExecutionStatus>(stream, 1, cuda::no_init)) {
            cuda::fill_bytes(stream, failures, 0);
        }

        void record_diffusion(StepOperation operation, int stage_index, int field_id) {
            const int count = operation == StepOperation::Diffusion ? 1 : 3;
            cuda::launch(stream, cuda::distribute<1>(1), detail::record_diffusion, failures.data(), results.data(), count, operation, submitted + 1, stage_index, field_id);
        }

        void check() {
            cuda::copy_bytes(stream, failures, readback, {.src_access_order = cuda::source_access_order::stream});
            stream.sync();
            readback.data()->raise();
        }
    };
}
#endif
