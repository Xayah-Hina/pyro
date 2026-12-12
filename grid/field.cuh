#ifndef PYRO_GRID_FIELD_CUH
#define PYRO_GRID_FIELD_CUH
#include "grid.cuh"
#include "../core/memory.cuh"
#include <type_traits>

namespace pyro {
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
}
#endif
