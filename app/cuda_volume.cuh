#ifndef PYRO_APP_CUDA_VOLUME_CUH
#define PYRO_APP_CUDA_VOLUME_CUH
#include <cstdint>
#include <cuda_runtime_api.h>

namespace pyro {
    struct CudaVolume {
        cudaExternalMemory_t memory{};
        cudaExternalSemaphore_t semaphore{};
        cudaMipmappedArray_t image{};
        cudaSurfaceObject_t surface{};
        cudaEvent_t begin{}, end{};
        unsigned size{};

        CudaVolume()                             = default;
        CudaVolume(const CudaVolume&)            = delete;
        CudaVolume& operator=(const CudaVolume&) = delete;
        ~CudaVolume();

        void bind(void* allocation, void* timeline, std::uint64_t bytes, unsigned resolution, bool profile);
        void publish(cudaStream_t stream, const float* values, std::uint64_t released) const;
        float elapsed() const;
    };
}
#endif
