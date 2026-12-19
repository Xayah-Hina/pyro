#ifndef PYRO_SOLVER_GRID_VECTOR_FIELD_CUH
#define PYRO_SOLVER_GRID_VECTOR_FIELD_CUH
#include "field.cuh"
#include "types.cuh"
#include <algorithm>
#include <concepts>
#include <cstddef>
#include <cuda/memory_pool>
#include <cuda/stream>
#include <type_traits>
#include <utility>

namespace pyro {
    template <typename GridType, typename Format, VectorLayout arrangement, Storage kind, typename Layers>
    struct VectorField;

    template <typename GridType, typename DataFormat, VectorLayout arrangement, Storage kind, typename Layers>
        requires std::same_as<typename DataFormat::Value, float>
    struct VectorField<GridType, DataFormat, arrangement, kind, Layers> {
        using Domain                                = GridType;
        using Format                                = DataFormat;
        static constexpr auto layout                = kind;
        static constexpr bool is_packed             = false;
        using Value                                 = float3;
        static constexpr VectorLayout vector_layout = arrangement;
        static constexpr bool collocated            = arrangement == VectorLayout::Cell || arrangement == VectorLayout::Vertex;

        template <Location face, Location edge>
        static constexpr Location component_site = arrangement == VectorLayout::MAC  ? face
                                                 : arrangement == VectorLayout::Edge ? edge
                                                 : arrangement == VectorLayout::Cell ? Location::Cell
                                                                                     : Location::Vertex;

        template <Location face, Location edge>
        using Component = Field<Domain, DataFormat, component_site<face, edge>, kind, Layers>;

        using X = Component<Location::FaceX, Location::EdgeX>;
        using Y = Component<Location::FaceY, Location::EdgeY>;
        using Z = Component<Location::FaceZ, Location::EdgeZ>;

        template <bool writable>
        struct View {
            using FieldType = VectorField;
            using Lattice   = std::conditional_t<collocated, X, void>;

            typename X::template View<writable> x;
            typename Y::template View<writable> y;
            typename Z::template View<writable> z;

            __device__ float3 load(int3 index) const
                requires collocated
            {
                return {x.load(index), y.load(index), z.load(index)};
            }

            __device__ float3 load(int i, int j, int k) const
                requires collocated
            {
                return load({i, j, k});
            }

            __device__ void store(int3 index, float3 value) const
                requires (writable && collocated)
            {
                x.store(index, value.x);
                y.store(index, value.y);
                z.store(index, value.z);
            }

            __device__ void store(int i, int j, int k, float3 value) const
                requires (writable && collocated)
            {
                store({i, j, k}, value);
            }
        };

        using ReadView  = View<false>;
        using WriteView = View<true>;

        X x;
        Y y;
        Z z;

        VectorField(cuda::stream_ref stream, cuda::device_memory_pool& pool)
            : x(stream, pool),
              y(stream, pool),
              z(stream, pool) {}

        ReadView read_view() const noexcept { return {x.read_view(), y.read_view(), z.read_view()}; }
        WriteView write_view() noexcept { return {x.write_view(), y.write_view(), z.write_view()}; }

        void fill(float3 value, cuda::stream_ref stream) {
            if constexpr (collocated) generate([value] __device__(float3) { return value; }, stream);
            else {
                x.fill(value.x, stream);
                y.fill(value.y, stream);
                z.fill(value.z, stream);
            }
        }

        template <typename Function>
        void generate(Function function, cuda::stream_ref stream) {
            if constexpr (collocated) detail::generate(write_view(), function, stream);
            else {
                x.generate([function] __device__(float3 p) { return function(p).x; }, stream);
                y.generate([function] __device__(float3 p) { return function(p).y; }, stream);
                z.generate([function] __device__(float3 p) { return function(p).z; }, stream);
            }
        }
    };

    template <typename GridType, typename DataFormat, VectorLayout arrangement, Storage kind, typename Layers>
        requires std::same_as<typename DataFormat::Value, float4> && (arrangement == VectorLayout::Cell || arrangement == VectorLayout::Vertex)
    struct VectorField<GridType, DataFormat, arrangement, kind, Layers> {
        using Domain                                = GridType;
        using Format                                = DataFormat;
        static constexpr auto layout                = kind;
        static constexpr bool is_packed             = true;
        using Value                                 = float3;
        using Packed                                = Field<Domain, DataFormat, arrangement == VectorLayout::Cell ? Location::Cell : Location::Vertex, kind, Layers>;
        static constexpr VectorLayout vector_layout = arrangement;
        static constexpr bool collocated            = true;

        template <bool writable>
        struct View {
            using FieldType = VectorField;
            using Lattice   = Packed;

            typename Packed::template View<writable> packed;

            __device__ float3 load(int3 index) const {
                const auto value = packed.load(index);
                return {value.x, value.y, value.z};
            }

            __device__ float3 load(int i, int j, int k) const { return load({i, j, k}); }

            __device__ void store(int3 index, float3 value) const
                requires writable
            {
                packed.store(index, {value.x, value.y, value.z, 0.f});
            }

            __device__ void store(int i, int j, int k, float3 value) const
                requires writable
            {
                store({i, j, k}, value);
            }
        };

        using ReadView  = View<false>;
        using WriteView = View<true>;

        Packed packed;

        VectorField(cuda::stream_ref stream, cuda::device_memory_pool& pool)
            : packed(stream, pool) {}

        ReadView read_view() const noexcept { return {packed.read_view()}; }
        WriteView write_view() noexcept { return {packed.write_view()}; }

        void fill(float3 value, cuda::stream_ref stream) { packed.fill({value.x, value.y, value.z, 0.f}, stream); }

        template <typename Function>
        void generate(Function function, cuda::stream_ref stream) {
            detail::generate(write_view(), function, stream);
        }
    };

    template <Axis axis, typename View>
    struct Channel {
        using Lattice = typename View::Lattice;
        View view;

        __device__ float load(int3 p) const {
            const auto v = view.load(p);
            return FieldAxis<Lattice, axis>::component(v);
        }

        __device__ void store(int3 p, float q) const {
            auto v                                 = view.load(p);
            FieldAxis<Lattice, axis>::component(v) = q;
            view.store(p, v);
        }

        __host__ __device__ static auto select(View v) {
            if constexpr (View::FieldType::is_packed) return Channel{v};
            else return FieldAxis<typename View::FieldType::X, axis>::component(v);
        }
    };

    // Components run serially and reuse storage, including packed vector fields.
    template <typename Operator, typename Vector>
    struct ComponentWorkspace {
        template <Axis axis>
        using Work = typename Operator::template Workspace<typename decltype(Channel<axis, typename Vector::ReadView>::select(std::declval<typename Vector::ReadView>()))::Lattice>;

        static constexpr std::size_t alignment  = std::max({Work<Axis::X>::alignment, Work<Axis::Y>::alignment, Work<Axis::Z>::alignment});
        static constexpr std::size_t byte_count = std::max({Work<Axis::X>::byte_count, Work<Axis::Y>::byte_count, Work<Axis::Z>::byte_count});
    };
}
#endif
