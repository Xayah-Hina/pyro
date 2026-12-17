#include "../numerics/transfer.cuh"
#include "cuda_volume.cuh"
#include <stdexcept>

namespace pyro {
    namespace {
        void check(cudaError_t status) {
            if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
        }

        template <Location site>
        __global__ void convert_volume(FieldView field, cudaSurfaceObject_t output, int3 extent) {
            const int3 p = Block3D<32, 4, 2>::index();
            if (p.x >= extent.x || p.y >= extent.y || p.z >= extent.z) return;
            const float value = Transfer<2>::stencil<site, Location::Cell>(p, [&](int3 q) {
                const int3 local{field.lower.x + (q.x == field.extent.x ? 0 : q.x), field.lower.y + (q.y == field.extent.y ? 0 : q.y), field.lower.z + (q.z == field.extent.z ? 0 : q.z)};
                if (field.storage == Storage::Array) {
                    if (field.precision == Precision::Single) {
                        if (field.channels == 1) return SurfaceView<FP32, false>{field.surface}.load(local);
                        if (field.channels == 2) return SurfaceView<FP32x2, false>{field.surface}.load(local).x;
                        return SurfaceView<FP32x4, false>{field.surface}.load(local).x;
                    }
                    if (field.channels == 1) return SurfaceView<FP16, false>{field.surface}.load(local);
                    if (field.channels == 2) return SurfaceView<FP16x2, false>{field.surface}.load(local).x;
                    return SurfaceView<FP16x4, false>{field.surface}.load(local).x;
                }
                const int index   = local.x + field.row_stride * local.y + field.slice_stride * local.z;
                const auto offset = static_cast<std::size_t>(index) * field.channels;
                if (field.precision == Precision::Single) return static_cast<const float*>(field.data)[offset];
                return FP16::decode(static_cast<const unsigned short*>(field.data)[offset]);
            });
            SurfaceView<FP16, true>{output}.store(p, value);
        }

        template <Location site>
        void launch(cudaStream_t stream, FieldView field, cudaSurfaceObject_t output, int3 extent) {
            convert_volume<site><<<Block3D<32, 4, 2>::blocks(extent), Block3D<32, 4, 2>::threads, 0, stream>>>(field, output, extent);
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

    void CudaVolume::bind(void* memory_handle, void* semaphore_handle, std::uint64_t bytes, std::array<int, 3> resolution, Location site, bool profile) {
        static constexpr auto kernels = []<std::size_t... i>(std::index_sequence<i...>) { return std::array{&launch<static_cast<Location>(i)>...}; }(std::make_index_sequence<8>{});
        convert                       = kernels[static_cast<unsigned>(site)];
        extent                        = {resolution[0], resolution[1], resolution[2]};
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
        description.extent     = make_cudaExtent(resolution[0], resolution[1], resolution[2]);
        description.flags      = cudaArraySurfaceLoadStore;
        description.numLevels  = 1;
        check(cudaExternalMemoryGetMappedMipmappedArray(&image, memory, &description));
        cudaResourceDesc view{};
        view.resType = cudaResourceTypeArray;
        check(cudaGetMipmappedArrayLevel(&view.res.array.array, image, 0));
        check(cudaCreateSurfaceObject(&surface, &view));
    }

    void CudaVolume::publish(cudaStream_t stream, FieldView field, std::uint64_t released) const {
        cudaExternalSemaphoreWaitParams wait{};
        wait.params.fence.value = released;
        check(cudaWaitExternalSemaphoresAsync(&semaphore, &wait, 1, stream));
        if (begin) check(cudaEventRecord(begin, stream));
        convert(stream, field, surface, extent);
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
