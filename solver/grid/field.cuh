#ifndef PYRO_SOLVER_GRID_FIELD_CUH
#define PYRO_SOLVER_GRID_FIELD_CUH
#include "grid.cuh"
#include "solver/core/block.cuh"
#include "solver/core/memory.cuh"
#include "types.cuh"
#include <concepts>
#include <cuda/algorithm>
#include <cuda/launch>
#include <cuda/memory_pool>
#include <cuda/stream>
#include <cuda_runtime.h>
#include <span>
#include <type_traits>

namespace pyro {
    namespace detail {
        template <typename Source, typename Target>
        inline constexpr bool same_site = [] {
            if constexpr (requires {
                              Source::vector_layout;
                              Target::vector_layout;
                          })
                return Source::vector_layout == Target::vector_layout;
            else if constexpr (requires {
                                   Source::location;
                                   Target::location;
                               })
                return Source::location == Target::location;
            else return false;
        }();

        template <typename View, bool writable>
        concept FieldView = std::same_as<View, typename View::FieldType::template View<writable>>;

        template <typename View>
        concept ReadableField = FieldView<View, false> || FieldView<View, true>;

        template <typename View>
        concept WritableField = FieldView<View, true>;

        template <typename View, typename Domain>
        concept OnGrid = std::same_as<typename View::FieldType::Domain, Domain>;

        template <typename A, typename B>
        concept SameGrid = OnGrid<A, typename B::FieldType::Domain>;

        template <typename Write, typename Function>
        __global__ void generate_field(Block3D::Config config, Write dst, Function function) {
            constexpr auto box = Write::Lattice::active_box;
            const int3 local   = cuda::gpu_thread.index_as<int>(cuda::grid, config);
            if (!Block3D::contains(local, box.extent)) return;
            const auto index    = box.global_index(local);
            const auto position = Write::Lattice::Domain::template index_to_world<Write::Lattice::location>(index);
            dst.store(index, function(position));
        }

        template <typename Write, typename Function>
        void generate(Write dst, Function function, cuda::stream_ref stream) {
            cuda::launch(stream, Block3D::config(Write::Lattice::active_box.extent), generate_field<Write, Function>, dst, function);
        }
    }

    template <typename F>
    inline constexpr int field_channels = sizeof(typename F::Value) / sizeof(float);

    template <int lower_x, int lower_y, int lower_z, int upper_x, int upper_y, int upper_z>
    struct Ghost {
        static constexpr int3 lower{lower_x, lower_y, lower_z};
        static constexpr int3 upper{upper_x, upper_y, upper_z};
    };

    using NoGhost = Ghost<0, 0, 0, 0, 0, 0>;

    template <typename GridType, typename DataFormat, Location site, Storage kind, typename Layers>
    struct Field {
        using Domain      = GridType;
        using Format      = DataFormat;
        using Value       = typename Format::Value;
        using GhostLayers = Layers;

        static constexpr bool is_packed    = false;
        static constexpr Location location = site;
        static constexpr Storage layout    = kind;

        static constexpr IndexBox active_box  = Domain::template index_box<site>();
        static constexpr IndexBox storage_box = active_box.expanded(Layers::lower, Layers::upper);
        static constexpr int alignment        = kind == Storage::Aligned32 ? 32 : kind == Storage::Aligned128 ? 128 : 0;

        using Memory = std::conditional_t<kind == Storage::Array, Array<Format>, Linear<Format, storage_box.extent.x, storage_box.extent.y, storage_box.extent.z, alignment, Layers::lower.x>>;

        template <bool writable>
        struct View {
            using FieldType = Field;
            using Lattice   = Field;

            std::conditional_t<writable, typename Memory::WriteView, typename Memory::ReadView> memory;

            __host__ __device__ static constexpr int offset(int3 index)
                requires (kind != Storage::Array)
            {
                constexpr auto box = storage_box;
                return Memory::ReadView::offset(box.local_index(index));
            }

            __device__ Value load(int3 index) const {
                constexpr auto box = storage_box;
                return memory.load(box.local_index(index));
            }

            __device__ Value load(int i, int j, int k) const { return load({i, j, k}); }

            __device__ void store(int3 index, Value value) const
                requires writable
            {
                constexpr auto box = storage_box;
                memory.store(box.local_index(index), value);
            }

            __device__ void store(int i, int j, int k, Value value) const
                requires writable
            {
                store({i, j, k}, value);
            }
        };

        using ReadView  = View<false>;
        using WriteView = View<true>;

        Memory storage;

        Field(cuda::stream_ref stream, cuda::device_memory_pool& pool)
            : storage([&] {
                  if constexpr (kind == Storage::Array) return Memory(storage_box.extent);
                  else return Memory(stream, pool);
              }()) {}

        ReadView read_view() const noexcept { return {storage.read_view()}; }
        WriteView write_view() noexcept { return {storage.write_view()}; }

        void fill(Value value, cuda::stream_ref stream) {
            if constexpr (kind == Storage::Linear && std::same_as<Layers, NoGhost> && std::same_as<Value, float>) {
                if (value == 0.f) {
                    cuda::fill_bytes(stream, storage.buffer, 0);
                    return;
                }
            }
            generate([value] __device__(float3) { return value; }, stream);
        }

        template <typename Function>
        void generate(Function function, cuda::stream_ref stream) {
            detail::generate(write_view(), function, stream);
        }

        void upload(std::span<const float> samples, cuda::stream_ref stream)
            requires (std::same_as<Format, FP32> && kind == Storage::Linear && std::same_as<Layers, NoGhost>)
        {
            cuda::copy_bytes(stream, samples, storage.buffer, {.src_access_order = cuda::source_access_order::during_api_call});
        }
    };

    template <typename Lattice, Axis axis>
    struct FieldAxis {
        template <typename T>
        __host__ __device__ static constexpr auto& component(T& v) {
            if constexpr (axis == Axis::X) return v.x;
            else if constexpr (axis == Axis::Y) return v.y;
            else return v.z;
        }

        static constexpr int bit       = 1 << static_cast<int>(axis);
        static constexpr bool on_grid  = (static_cast<int>(Lattice::location) & bit) != 0;
        static constexpr int length    = component(Lattice::Domain::resolution);
        static constexpr float spacing = component(Lattice::Domain::spacing);
        static constexpr int count     = component(Lattice::active_box.extent);
        static constexpr int lower     = component(Lattice::GhostLayers::lower);
        static constexpr int upper     = component(Lattice::GhostLayers::upper);
    };
}
#endif
