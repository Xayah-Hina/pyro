#ifndef PYRO_FLUID_STEP_WORKSPACE_CUH
#define PYRO_FLUID_STEP_WORKSPACE_CUH
#include <algorithm>
#include <cstddef>
#include <cuda/buffer>
#include <cuda/memory_pool>
#include <cuda/stream>

namespace pyro {
    struct StepWorkspace {
        std::size_t velocity{}, faces{}, force{}, coupled{}, passive{}, projection{}, diffusion{}, face_viscosity{};
        cuda::buffer<std::byte, cuda::mr::device_accessible> storage;

        StepWorkspace(cuda::stream_ref stream, cuda::device_memory_pool& pool)
            : storage(stream, pool.as_ref()) {}

        std::size_t prepare(bool independent, cuda::stream_ref stream, cuda::device_memory_pool& pool) {
            const auto bytes = std::max({velocity, faces, force, coupled, passive, projection, diffusion, independent ? face_viscosity : 0});
            if (bytes) storage = cuda::make_buffer<std::byte>(stream, pool.as_ref(), bytes, cuda::no_init);
            return bytes;
        }
    };
}
#endif
