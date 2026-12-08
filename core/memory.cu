#include "memory.cuh"
#include <stdexcept>
#include <utility>
namespace pyro {
    template <typename Format>
    Array<Format>::Array(int3 extent) {
        const auto channel = Format::channel_desc();
        const auto array_result = cudaMalloc3DArray(&array, &channel, make_cudaExtent(extent.x, extent.y, extent.z), cudaArraySurfaceLoadStore);
        if (array_result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(array_result));

        cudaResourceDesc resource{};
        resource.resType         = cudaResourceTypeArray;
        resource.res.array.array = array;
        const auto surface_result = cudaCreateSurfaceObject(&surface, &resource);
        if (surface_result != cudaSuccess) {
            cudaFreeArray(array);
            throw std::runtime_error(cudaGetErrorString(surface_result));
        }

        cudaTextureDesc sampling{};
        for (auto& address : sampling.addressMode) address = cudaAddressModeClamp;
        sampling.filterMode = cudaFilterModeLinear;
        sampling.readMode   = cudaReadModeElementType;
        const auto texture_result = cudaCreateTextureObject(&texture, &resource, &sampling, nullptr);
        if (texture_result != cudaSuccess) {
            cudaDestroySurfaceObject(surface);
            cudaFreeArray(array);
            throw std::runtime_error(cudaGetErrorString(texture_result));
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
