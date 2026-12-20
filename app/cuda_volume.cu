#include "cuda_volume.cuh"
#include "solver/core/block.cuh"
#include "solver/core/memory.cuh"
#include "solver/grid/types.cuh"
#include "solver/numerics/transfer.cuh"
#include "solver/simulation.cuh"
#include <concepts>
#include <cstddef>
#include <cuda/launch>
#include <cuda/std/array>
#include <cuda/std/bit>
#include <stdexcept>
#include <utility>

namespace pyro::app {
    namespace {
        void check(cudaError_t status) {
            if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
        }

        template <Location site, typename Format, bool array>
        __global__ void convert_volume(Block3D::Config config, OutputFieldView field, cudaSurfaceObject_t output, int3 extent, unsigned channel) {
            const int3 p = cuda::gpu_thread.index_as<int>(cuda::grid, config);
            if (!Block3D::contains(p, extent)) return;
            const float value = Transfer<2>::stencil<site, Location::Cell>(p, [&](int3 q) {
                const int3 local{field.lower.x + q.x, field.lower.y + q.y, field.lower.z + q.z};
                if constexpr (array) {
                    const auto v = SurfaceView<Format, false>{field.surface}.load(local);
                    if constexpr (std::same_as<typename Format::Value, float>) return v;
                    else return cuda::std::bit_cast<cuda::std::array<float, sizeof(v) / sizeof(float)>>(v)[channel];
                } else {
                    const int index   = local.x + field.row_stride * local.y + field.slice_stride * local.z;
                    const auto offset = static_cast<std::size_t>(index) * field.channels + channel;
                    return Format::decode(static_cast<const typename Format::Element*>(field.data)[offset]);
                }
            });
            SurfaceView<FP16, true>{output}.store(p, value);
        }

        template <Location site, typename Format, bool array>
        void launch(cuda::stream_ref stream, OutputFieldView field, cudaSurfaceObject_t output, int3 extent, unsigned channel) {
            cuda::launch(stream, Block3D::config(extent), convert_volume<site, Format, array>, field, output, extent, channel);
        }
    }

    CudaVolume::~CudaVolume() {
        if (surface) cudaDestroySurfaceObject(surface);
        if (image) cudaFreeMipmappedArray(image);
        if (semaphore) cudaDestroyExternalSemaphore(semaphore);
        if (memory) cudaDestroyExternalMemory(memory);
    }

    void CudaVolume::bind(void* memory_handle, void* semaphore_handle, std::uint64_t bytes, std::array<int, 3> resolution, OutputFieldView source, unsigned channel, cuda::device_ref gpu, bool profile) {
        this->channel     = channel;
        const auto select = [&]<typename Format, bool array>() {
            static constexpr auto kernels = []<std::size_t... i>(std::index_sequence<i...>) { return std::array{&launch<static_cast<Location>(i), Format, array>...}; }(std::make_index_sequence<8>{});
            convert                       = kernels[static_cast<unsigned>(source.site)];
        };
        const auto bind_format = [&]<typename Scalar, typename Pair, typename Quad>() {
            if (source.storage != Storage::Array) select.template operator()<Scalar, false>();
            else if (source.channels == 1) select.template operator()<Scalar, true>();
            else if (source.channels == 2) select.template operator()<Pair, true>();
            else select.template operator()<Quad, true>();
        };
        if (source.precision == Precision::Single) bind_format.template operator()<FP32, FP32x2, FP32x4>();
        else bind_format.template operator()<FP16, FP16x2, FP16x4>();
        extent = {resolution[0], resolution[1], resolution[2]};
        if (profile) {
            begin = cuda::timed_event{gpu};
            end   = cuda::timed_event{gpu};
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
        description.extent     = make_cudaExtent(resolution[0], resolution[1], resolution[2]);
        description.flags      = cudaArraySurfaceLoadStore;
        description.numLevels  = 1;
        check(cudaExternalMemoryGetMappedMipmappedArray(&image, memory, &description));
        cudaResourceDesc view{};
        view.resType = cudaResourceTypeArray;
        check(cudaGetMipmappedArrayLevel(&view.res.array.array, image, 0));
        check(cudaCreateSurfaceObject(&surface, &view));
    }

    void CudaVolume::publish(cuda::stream_ref stream, OutputFieldView field, std::uint64_t released) const {
        cudaExternalSemaphoreWaitParams wait{};
        wait.params.fence.value = released;
        check(cudaWaitExternalSemaphoresAsync(&semaphore, &wait, 1, stream.get()));
        if (begin) begin.record(stream);
        convert(stream, field, surface, extent, channel);
        if (end) end.record(stream);
        cudaExternalSemaphoreSignalParams signal{};
        signal.params.fence.value = released + 1;
        check(cudaSignalExternalSemaphoresAsync(&semaphore, &signal, 1, stream.get()));
    }

    float CudaVolume::elapsed() const { return static_cast<float>((end - begin).count()) * 1.e-6f; }
}
