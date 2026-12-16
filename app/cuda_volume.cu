#include "../scene/plume.cuh"
#include "../scene/vortex.cuh"
#include "cuda_volume.cuh"
#include <cstdint>
#include <cstring>
#include <cuda/stream>
#include <cuda_fp16.h>
#include <optional>
#include <stdexcept>

namespace pyro {
    namespace {
        void check(cudaError_t status) {
            if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
        }

        struct ImportedVolume {
            cudaExternalMemory_t memory{};
            cudaExternalSemaphore_t semaphore{};
            cudaMipmappedArray_t image{};
            cudaSurfaceObject_t surface{};

            ImportedVolume()                                 = default;
            ImportedVolume(const ImportedVolume&)            = delete;
            ImportedVolume& operator=(const ImportedVolume&) = delete;

            ~ImportedVolume() {
                if (surface) cudaDestroySurfaceObject(surface);
                if (image) cudaFreeMipmappedArray(image);
                if (semaphore) cudaDestroyExternalSemaphore(semaphore);
                if (memory) cudaDestroyExternalMemory(memory);
            }

            template <typename Case, CudaVolume::Format kind>
            void bind(CudaVolume::Target target) {
                cudaExternalMemoryHandleDesc allocation{};
                allocation.type                = cudaExternalMemoryHandleTypeOpaqueWin32;
                allocation.handle.win32.handle = target.memory;
                allocation.size                = target.bytes;
                allocation.flags               = cudaExternalMemoryDedicated;
                check(cudaImportExternalMemory(&memory, &allocation));
                cudaExternalSemaphoreHandleDesc timeline{};
                timeline.type                = cudaExternalSemaphoreHandleTypeTimelineSemaphoreWin32;
                timeline.handle.win32.handle = target.semaphore;
                check(cudaImportExternalSemaphore(&semaphore, &timeline));

                cudaExternalMemoryMipmappedArrayDesc description{};
                if constexpr (kind == CudaVolume::Format::ScalarComparison) description.formatDesc = cudaCreateChannelDesc<uchar2>();
                else description.formatDesc = cudaCreateChannelDescHalf();
                constexpr auto n      = Case::Domain::resolution;
                description.extent    = make_cudaExtent(n.x, n.y, n.z);
                description.flags     = cudaArraySurfaceLoadStore;
                description.numLevels = 1;
                check(cudaExternalMemoryGetMappedMipmappedArray(&image, memory, &description));
                cudaResourceDesc view{};
                view.resType = cudaResourceTypeArray;
                check(cudaGetMipmappedArrayLevel(&view.res.array.array, image, 0));
                check(cudaCreateSurfaceObject(&surface, &view));
            }

            template <typename Case, CudaVolume::Format kind>
            void write(cuda::stream_ref stream, typename Case::Scalar::ReadView field, std::uint64_t steps) const {
                if constexpr (kind == CudaVolume::Format::ScalarComparison) ControlVolume<typename Case::Scalar>::template launch<ImportedVolume>(stream, field, surface, Case::exact(steps));
                else ControlVolume<typename Case::Scalar>::template launch<ImportedVolume>(stream, field, surface);
            }

            template <typename Read>
            __device__ static void run(int3 p, Read density, cudaSurfaceObject_t target) {
                surf3Dwrite(__half_as_ushort(__float2half_rn(density.load(p))), target, p.x * sizeof(unsigned short), p.y, p.z);
            }

            template <typename Read, typename Exact>
            __device__ static void run(int3 p, Read tracer, cudaSurfaceObject_t target, Exact exact) {
                const auto point  = Read::FieldType::Domain::template index_to_world<Location::Cell>(p);
                const auto sample = make_uchar2(__float2uint_rn(255.f * __saturatef(tracer.load(p))), __float2uint_rn(255.f * exact(point)));
                surf3Dwrite(sample, target, p.x * sizeof(uchar2), p.y, p.z);
            }
        };
    }

    CudaVolume CudaVolume::describe(Scene id, unsigned size) {
        CudaVolume grid{id, size};
        const auto bind = [&]<typename Case, Format kind>() {
            constexpr auto o   = Case::Domain::origin;
            constexpr auto e   = Case::Domain::physical_extent;
            grid.origin        = {o.x, o.y, o.z};
            grid.extent        = {e.x, e.y, e.z};
            grid.default_steps = Case::default_steps;
            grid.format        = kind;
            grid.run           = &simulate<Case, kind>;
        };

        const auto vortex = [&]<int n>() {
            switch (id) {
            case Scene::Free: return bind.template operator()<scene::Vortex<n, scene::VortexMode::Free>, Format::ScalarComparison>();
            case Scene::Prescribed: return bind.template operator()<scene::Vortex<n, scene::VortexMode::Prescribed>, Format::ScalarComparison>();
            case Scene::Unprojected: return bind.template operator()<scene::Vortex<n, scene::VortexMode::Unprojected>, Format::ScalarComparison>();
            default: throw std::invalid_argument("Unknown vortex mode");
            }
        };

        if (id == Scene::Plume) {
            if (size == 256) bind.template operator()<scene::Plume<256>, Format::Density>();
            else if (size == 512) bind.template operator()<scene::Plume<512>, Format::Density>();
            else throw std::invalid_argument("Unknown plume grid");
        } else if (size == 128) vortex.template operator()<128>();
        else if (size == 256) vortex.template operator()<256>();
        else if (size == 512) vortex.template operator()<512>();
        else throw std::invalid_argument("Unknown vortex grid");

        cudaDeviceProp gpu{};
        check(cudaGetDeviceProperties(&gpu, 0));
        std::memcpy(grid.uuid.data(), gpu.uuid.bytes, grid.uuid.size());
        return grid;
    }

    template <typename Case, CudaVolume::Format kind>
    void CudaVolume::simulate(Target target, const Loop& loop, Metrics* metrics) {
        check(cudaSetDevice(0));
        ImportedVolume volume;
        volume.bind<Case, kind>(target);

        Case::run([&](cuda::stream_ref stream, const auto& fields, auto&& advance, auto&& finish) {
            std::optional<Timing<StepPhase>> timing;
            std::optional<Timing<Metrics::Stage>> frame;
            if (metrics) {
                timing.emplace(stream, 16);
                frame.emplace(stream, 2);
            }

            std::uint64_t submitted{};
            loop([&](unsigned steps, uint64_t released) {
                if (metrics) {
                    frame->reset();
                    timing->reset();
                }
                const int simulation = frame ? frame->begin(Metrics::Simulation, 0) : -1;
                const auto field     = advance(steps, timing ? &*timing : nullptr);
                submitted += steps;
                if (frame) frame->end(simulation);

                cudaExternalSemaphoreWaitParams wait{};
                wait.params.fence.value = released;
                check(cudaWaitExternalSemaphoresAsync(&volume.semaphore, &wait, 1, stream.get()));
                const int transfer = frame ? frame->begin(Metrics::Transfer, 0) : -1;
                volume.write<Case, kind>(stream, field, submitted);
                if (frame) frame->end(transfer);
                check(cudaGetLastError());
                cudaExternalSemaphoreSignalParams signal{};
                signal.params.fence.value = released + 1;
                check(cudaSignalExternalSemaphoresAsync(&volume.semaphore, &signal, 1, stream.get()));
                finish();

                if (!timing) return;
                metrics->step = submitted;
                metrics->time = double(submitted) * Case::dt;
                metrics->ms.fill(0.f);
                frame->collect(false);
                timing->collect(false);
                for (const auto& row : frame->records) metrics->ms[row.label] += row.ms;
                for (const auto& row : timing->records) {
                    switch (row.label) {
                    case StepPhase::Predict:
                    case StepPhase::Viscosity: metrics->ms[Metrics::Velocity] += row.ms; break;
                    case StepPhase::Forces:
                    case StepPhase::FinalForces: metrics->ms[Metrics::Forces] += row.ms; break;
                    case StepPhase::Solve: metrics->ms[Metrics::Pressure] += row.ms; break;
                    case StepPhase::Faces:
                    case StepPhase::Rhs:
                    case StepPhase::Correct: metrics->ms[Metrics::Projection] += row.ms; break;
                    case StepPhase::Field:
                        switch (fields[row.index]) {
                        case scene::Quantity::Smoke:
                        case scene::Quantity::Tracer: metrics->ms[Metrics::Density] += row.ms; break;
                        case scene::Quantity::Temperature: metrics->ms[Metrics::Temperature] += row.ms; break;
                        }
                        break;
                    case StepPhase::Updates: metrics->ms[Metrics::Sources] += row.ms; break;
                    case StepPhase::Coupled:
                    case StepPhase::Map:
                    case StepPhase::DiffusePre:
                    case StepPhase::DiffusePost: throw std::logic_error("Unmapped timing stage in scene");
                    }
                }
            });
        });
    }
}
