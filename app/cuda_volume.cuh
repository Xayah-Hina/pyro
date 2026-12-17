#ifndef PYRO_APP_CUDA_VOLUME_CUH
#define PYRO_APP_CUDA_VOLUME_CUH
#include "solver/simulation.cuh"

namespace pyro::app {
    struct CudaVolume {
        cudaExternalMemory_t memory{};
        cudaExternalSemaphore_t semaphore{};
        cudaMipmappedArray_t image{};
        cudaSurfaceObject_t surface{};
        cudaEvent_t begin{}, end{};
        int3 extent;
        unsigned channel;
        void (*convert)(cudaStream_t, FieldView, cudaSurfaceObject_t, int3, unsigned);

        CudaVolume()                             = default;
        CudaVolume(const CudaVolume&)            = delete;
        CudaVolume& operator=(const CudaVolume&) = delete;
        ~CudaVolume();

        void bind(void* allocation, void* timeline, std::uint64_t bytes, std::array<int, 3> resolution, FieldView source, unsigned channel, bool profile);
        void publish(cudaStream_t stream, FieldView field, std::uint64_t released) const;
        float elapsed() const;
    };
}
#endif
