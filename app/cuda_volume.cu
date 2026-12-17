#include "cuda_volume.cuh"
#include <cuda_fp16.h>
#include <stdexcept>

namespace pyro {
    namespace {
        __global__ void convert_volume(const float* values, cudaSurfaceObject_t surface, unsigned n) {
            const unsigned x  = blockIdx.x * blockDim.x + threadIdx.x;
            const unsigned y  = blockIdx.y * blockDim.y + threadIdx.y;
            const unsigned z  = blockIdx.z * blockDim.z + threadIdx.z;
            const float value = values[(z * n + y) * n + x];
            surf3Dwrite(__half_as_ushort(__float2half_rn(value)), surface, x * sizeof(unsigned short), y, z);
        }

        void check(cudaError_t status) {
            if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
        }
    }

    CudaVolume::~CudaVolume() {
        if (end) cudaEventDestroy(end);
        if (begin) cudaEventDestroy(begin);
        if (surface) cudaDestroySurfaceObject(surface);
        if (image) cudaFreeMipmappedArray(image);
        if (semaphore) cudaDestroyExternalSemaphore(semaphore);
        if (memory) cudaDestroyExternalMemory(memory);
    }

    void CudaVolume::bind(void* memory_handle, void* semaphore_handle, std::uint64_t bytes, unsigned resolution, bool profile) {
        size = resolution;
        if (profile) {
            check(cudaEventCreate(&begin));
            check(cudaEventCreate(&end));
        }
        cudaExternalMemoryHandleDesc allocation{};
        allocation.type                = cudaExternalMemoryHandleTypeOpaqueWin32;
        allocation.handle.win32.handle = memory_handle;
        allocation.size                = bytes;
        allocation.flags               = cudaExternalMemoryDedicated;
        check(cudaImportExternalMemory(&memory, &allocation));
        cudaExternalSemaphoreHandleDesc timeline{};
        timeline.type                = cudaExternalSemaphoreHandleTypeTimelineSemaphoreWin32;
        timeline.handle.win32.handle = semaphore_handle;
        check(cudaImportExternalSemaphore(&semaphore, &timeline));

        cudaExternalMemoryMipmappedArrayDesc description{};
        description.formatDesc = cudaCreateChannelDescHalf();
        description.extent     = make_cudaExtent(size, size, size);
        description.flags      = cudaArraySurfaceLoadStore;
        description.numLevels  = 1;
        check(cudaExternalMemoryGetMappedMipmappedArray(&image, memory, &description));
        cudaResourceDesc view{};
        view.resType = cudaResourceTypeArray;
        check(cudaGetMipmappedArrayLevel(&view.res.array.array, image, 0));
        check(cudaCreateSurfaceObject(&surface, &view));
    }

    void CudaVolume::publish(cudaStream_t stream, const float* values, std::uint64_t released) const {
        cudaExternalSemaphoreWaitParams wait{};
        wait.params.fence.value = released;
        check(cudaWaitExternalSemaphoresAsync(&semaphore, &wait, 1, stream));
        if (begin) check(cudaEventRecord(begin, stream));
        const dim3 threads{32, 4, 2};
        const dim3 blocks{size / threads.x, size / threads.y, size / threads.z};
        convert_volume<<<blocks, threads, 0, stream>>>(values, surface, size);
        check(cudaGetLastError());
        if (end) check(cudaEventRecord(end, stream));
        cudaExternalSemaphoreSignalParams signal{};
        signal.params.fence.value = released + 1;
        check(cudaSignalExternalSemaphoresAsync(&semaphore, &signal, 1, stream));
    }

    float CudaVolume::elapsed() const {
        float ms;
        check(cudaEventElapsedTime(&ms, begin, end));
        return ms;
    }
}
