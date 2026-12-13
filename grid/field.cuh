#ifndef PYRO_GRID_FIELD_CUH
#define PYRO_GRID_FIELD_CUH
#include "grid.cuh"
#include "../core/memory.cuh"
#include <concepts>
#include <cuda_runtime.h>
#include <type_traits>

namespace pyro {
    namespace detail {
        template <typename Read, typename Write>
        concept SameGrid = std::same_as<typename Read::FieldType::Domain, typename Write::FieldType::Domain>
                        && (Read::FieldType::periodic == Write::FieldType::periodic)
                        && std::same_as<Write, typename Write::FieldType::WriteView>;
    }

    template <int lower_x = 0, int lower_y = lower_x, int lower_z = lower_x, int upper_x = lower_x, int upper_y = lower_y, int upper_z = lower_z>
    struct Ghost {
        static constexpr int3 lower{lower_x, lower_y, lower_z};
        static constexpr int3 upper{upper_x, upper_y, upper_z};
    };

    template <typename GridType, typename DataFormat, Location site, Storage kind, PeriodicAxes axes = PeriodicAxes::None, typename Layers = Ghost<>>
    struct Field {
        using Domain      = GridType;
        using Format      = DataFormat;
        using Value       = typename Format::Value;
        using GhostLayers = Layers;

        static constexpr Location location     = site;
        static constexpr Storage layout        = kind;
        static constexpr PeriodicAxes periodic = axes;
        static constexpr IndexBox logical_box  = Domain::template index_box<site>();
        static constexpr IndexBox active_box   = Domain::template index_box<site>(axes);
        static constexpr IndexBox storage_box  = active_box.expanded(Layers::lower, Layers::upper);
        static constexpr int alignment         = kind == Storage::Aligned32 ? 32 : kind == Storage::Aligned128 ? 128 : 0;

        using Memory = std::conditional_t<kind == Storage::Array, Array<Format>, Linear<Format, storage_box.extent.x, storage_box.extent.y, storage_box.extent.z, alignment, Layers::lower.x>>;

        template <bool writable>
        struct View {
            using FieldType = Field;
            using Lattice   = Field;

            std::conditional_t<writable, typename Memory::WriteView, typename Memory::ReadView> memory;

            __host__ __device__ static constexpr int offset(int3 index) requires (kind != Storage::Array) {
                constexpr auto box = storage_box;
                return Memory::ReadView::offset(box.local_index(index));
            }

            __device__ Value load(int3 index) const {
                constexpr auto box = storage_box;
                return memory.load(box.local_index(index));
            }
            __device__ Value load(int i, int j, int k) const { return load({i, j, k}); }

            __device__ void store(int3 index, Value value) const requires writable {
                constexpr auto box = storage_box;
                memory.store(box.local_index(index), value);
            }
            __device__ void store(int i, int j, int k, Value value) const requires writable { store({i, j, k}, value); }
        };

        using ReadView  = View<false>;
        using WriteView = View<true>;

        Memory storage;

        Field() requires (kind == Storage::Array) : storage(storage_box.extent) {}
        Field(cuda::stream_ref stream, cuda::device_memory_pool& pool) requires (kind != Storage::Array) : storage(stream, pool) {}

        ReadView read_view() const noexcept { return {storage.read_view()}; }
        WriteView write_view() noexcept { return {storage.write_view()}; }
    };

    template <typename Lattice, Axis axis>
    struct FieldAxis {
        using Domain = typename Lattice::Domain;

        template <typename T>
        __host__ __device__ static constexpr auto& component(T& v) {
            if constexpr (axis == Axis::X) return v.x;
            else if constexpr (axis == Axis::Y) return v.y;
            else return v.z;
        }

        static constexpr int bit       = 1 << static_cast<int>(axis);
        static constexpr bool periodic = (static_cast<int>(Lattice::periodic) & bit) != 0;
        static constexpr bool on_grid  = (static_cast<int>(Lattice::location) & bit) != 0;
        static constexpr int length    = component(Domain::resolution);
        static constexpr float spacing = component(Domain::spacing);
        static constexpr int count     = component(Lattice::active_box.extent);
        static constexpr int lower     = component(Lattice::GhostLayers::lower);
        static constexpr int upper     = component(Lattice::GhostLayers::upper);

        __host__ __device__ static constexpr int wrap(int i) {
            const int r = i % length;
            return r < 0 ? r + length : r;
        }
        __host__ __device__ static float wrap(float coordinate) {
            const float r = fmodf(coordinate, static_cast<float>(length));
            const float wrapped = r < 0.f ? r + length : r;
            return wrapped == length ? 0.f : wrapped;
        }
    };
}
#endif
