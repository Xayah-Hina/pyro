#include "memory.cuh"
#include <stdexcept>
#include <utility>

namespace pyro {
    template <typename Format>
    Array<Format>::Array(int3 extent) {
        const auto channel      = Format::channel_desc();
        const auto array_result = cudaMalloc3DArray(&array, &channel, make_cudaExtent(extent.x, extent.y, extent.z), cudaArraySurfaceLoadStore);
        if (array_result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(array_result));

        cudaResourceDesc resource{};
        resource.resType          = cudaResourceTypeArray;
        resource.res.array.array  = array;
        const auto surface_result = cudaCreateSurfaceObject(&surface, &resource);
        if (surface_result != cudaSuccess) {
            cudaFreeArray(array);
            throw std::runtime_error(cudaGetErrorString(surface_result));
        }
    }

    template <typename Format>
    Array<Format>::~Array() {
        if (surface) cudaDestroySurfaceObject(surface);
        if (array) cudaFreeArray(array);
    }

    template <typename Format>
    Array<Format>::Array(Array&& other) noexcept
        : array(std::exchange(other.array, nullptr)),
          surface(std::exchange(other.surface, 0)) {}

    template <typename Format>
    Array<Format>& Array<Format>::operator=(Array&& other) noexcept {
        Array replacement(std::move(other));
        std::swap(array, replacement.array);
        std::swap(surface, replacement.surface);
        return *this;
    }

    template struct Array<FP16>;
    template struct Array<FP16x2>;
    template struct Array<FP16x4>;
    template struct Array<FP32>;
    template struct Array<FP32x2>;
    template struct Array<FP32x4>;

    Texture::Texture(cudaArray_t array, const cudaTextureDesc& descriptor) {
        cudaResourceDesc resource{};
        resource.resType         = cudaResourceTypeArray;
        resource.res.array.array = array;
        const auto result        = cudaCreateTextureObject(&texture, &resource, &descriptor, nullptr);
        if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
    }

    Texture::~Texture() {
        if (texture) cudaDestroyTextureObject(texture);
    }

    Texture::Texture(Texture&& other) noexcept
        : texture(std::exchange(other.texture, 0)) {}

    Texture& Texture::operator=(Texture&& other) noexcept {
        Texture replacement(std::move(other));
        std::swap(texture, replacement.texture);
        return *this;
    }
}
