#include "field.cuh"
#include <stdexcept>
#include <utility>
namespace pyro {
    static void check_cuda(cudaError_t result) {
        if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
    }
    template <typename Format>
    Array<Format>::Array(int3 extent) {
        const auto channel = Format::channel_desc();
        check_cuda(cudaMalloc3DArray(&array, &channel, make_cudaExtent(extent.x, extent.y, extent.z), cudaArraySurfaceLoadStore));
        cudaResourceDesc resource{};
        resource.resType         = cudaResourceTypeArray;
        resource.res.array.array = array;
        cudaTextureDesc sampling{};
        for (auto& address : sampling.addressMode) address = cudaAddressModeClamp;
        sampling.filterMode = cudaFilterModeLinear;
        sampling.readMode   = cudaReadModeElementType;
        try {
            check_cuda(cudaCreateSurfaceObject(&surface, &resource));
            check_cuda(cudaCreateTextureObject(&texture, &resource, &sampling, nullptr));
        } catch (...) {
            if (surface) cudaDestroySurfaceObject(surface);
            cudaFreeArray(array);
            throw;
        }
    }
    template <typename Format>
    Array<Format>::~Array() {
        if (texture) cudaDestroyTextureObject(texture);
        if (surface) cudaDestroySurfaceObject(surface);
        if (array) cudaFreeArray(array);
    }
    template <typename Format>
    Array<Format>::Array(Array&& other) noexcept
        : array(std::exchange(other.array, nullptr)),
          surface(std::exchange(other.surface, 0)),
          texture(std::exchange(other.texture, 0)) {}
    template <typename Format>
    Array<Format>& Array<Format>::operator=(Array&& other) noexcept {
        Array replacement(std::move(other));
        std::swap(array, replacement.array);
        std::swap(surface, replacement.surface);
        std::swap(texture, replacement.texture);
        return *this;
    }
    template struct Array<FP16>;
    template struct Array<FP32>;
    template struct Array<FP16x4>;
    template struct Array<FP32x4>;
}
