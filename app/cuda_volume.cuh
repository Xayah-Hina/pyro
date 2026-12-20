#ifndef PYRO_APP_CUDA_VOLUME_CUH
#define PYRO_APP_CUDA_VOLUME_CUH
#include "solver/simulation.cuh"
#include <array>
#include <cstdint>
#include <cuda/devices>
#include <cuda/stream>
#include <cuda_runtime_api.h>

namespace pyro::app {
    struct CudaVolume {
        cudaExternalMemory_t memory{};
        cudaExternalSemaphore_t semaphore{};
        cudaMipmappedArray_t image{};
        cudaSurfaceObject_t surface{};
        cuda::timed_event begin{cuda::no_init}, end{cuda::no_init};
        int3 extent;
        unsigned channel;
        void (*convert)(cuda::stream_ref, OutputFieldView, cudaSurfaceObject_t, int3, unsigned);

        CudaVolume()                             = default;
        CudaVolume(const CudaVolume&)            = delete;
        CudaVolume& operator=(const CudaVolume&) = delete;
        ~CudaVolume();

        void bind(void* allocation, void* timeline, std::uint64_t bytes, std::array<int, 3> resolution, OutputFieldView source, unsigned channel, cuda::device_ref gpu, bool profile);
        void publish(cuda::stream_ref stream, OutputFieldView field, std::uint64_t released) const;
        float elapsed() const;
    };
}
#endif
