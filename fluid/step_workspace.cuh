#ifndef PYRO_FLUID_STEP_WORKSPACE_CUH
#define PYRO_FLUID_STEP_WORKSPACE_CUH
#include <algorithm>
#include <cstddef>
#include <cuda/buffer>
#include <cuda/memory_pool>
#include <cuda/stream>

namespace pyro {
    struct StepWorkspace {
        std::size_t bytes{};
        cuda::buffer<std::byte, cuda::mr::device_accessible> storage;

        StepWorkspace(cuda::stream_ref stream, cuda::device_memory_pool& pool)
            : storage(stream, pool.as_ref()) {}

        void require(std::size_t size) { bytes = std::max(bytes, size); }

        std::size_t prepare(cuda::stream_ref stream, cuda::device_memory_pool& pool) {
            if (bytes) storage = cuda::make_buffer<std::byte>(stream, pool.as_ref(), bytes, cuda::no_init);
            return bytes;
        }
    };
}
#endif
