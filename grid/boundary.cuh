#ifndef PYRO_GRID_BOUNDARY_CUH
#define PYRO_GRID_BOUNDARY_CUH
#include "field.cuh"
#include <cuda/std/array>
#include <cuda/std/bit>
#include <cuda/stream>
#include <cuda_runtime.h>

namespace pyro {
    enum struct Axis : unsigned char { X, Y, Z };
    enum struct Side : unsigned char { Low, High };
    enum struct Condition : unsigned char { Dirichlet, Neumann, Robin };
    enum struct Extension : unsigned char { Constrained, Constant, Clamp, Even, Odd, Linear };
    enum struct GhostRegion : unsigned char { Faces, Full };

    struct Affine {
        float scale = 1.f;
        float bias  = 0.f;

        __host__ __device__ float apply(float value) const { return fmaf(scale, value, bias); }
    };

    struct FaceCondition {
        Condition kind = Condition::Neumann;
        float a = 1.f;
        float b = 1.f;

        __host__ __device__ constexpr bool prescribed() const { return kind == Condition::Dirichlet || (kind == Condition::Robin && b == 0.f); }

        __host__ __device__ constexpr Affine affine(float distance, float value) const {
            if (kind == Condition::Dirichlet) return {-1.f, 2.f * value};
            if (kind == Condition::Neumann) return {1.f, 2.f * distance * value};
            const float inverse = 1.f / (b + a * distance);
            return {(b - a * distance) * inverse, 2.f * distance * value * inverse};
        }

        __host__ __device__ constexpr Affine affine(float distance, float value, float endpoint) const {
            if (kind != Condition::Robin || b == 0.f) return affine(distance, value);
            return {1.f, 2.f * distance * (value - a * endpoint) / b};
        }
    };

    template <typename T>
    struct BoundaryValues {
        T x_low{}, x_high{}, y_low{}, y_high{}, z_low{}, z_high{};

        __host__ __device__ constexpr T at(Axis axis, Side side, int3 = {}) const {
            if (axis == Axis::X) return side == Side::Low ? x_low : x_high;
            if (axis == Axis::Y) return side == Side::Low ? y_low : y_high;
            return side == Side::Low ? z_low : z_high;
        }
    };

    using BoundaryConditions = BoundaryValues<FaceCondition>;

    template <typename Lattice, Axis axis>
    struct BoundaryAxis {
        using Domain = typename Lattice::Domain;

        template <typename T>
        __host__ __device__ static constexpr auto& component(T& v) {
            if constexpr (axis == Axis::X) return v.x;
            if constexpr (axis == Axis::Y) return v.y;
            return v.z;
        }

        static constexpr int bit        = 1 << static_cast<int>(axis);
        static constexpr bool periodic  = (static_cast<int>(Lattice::periodic) & bit) != 0;
        static constexpr bool on_grid   = (static_cast<int>(Lattice::location) & bit) != 0;
        static constexpr int length     = component(Domain::resolution);
        static constexpr float spacing  = component(Domain::spacing);
        static constexpr int count      = component(Lattice::active_box.extent);
        static constexpr int lower      = component(Lattice::GhostLayers::lower);
        static constexpr int upper      = component(Lattice::GhostLayers::upper);

        template <GhostRegion region>
        __host__ __device__ static constexpr IndexBox plane() {
            constexpr auto active  = Lattice::active_box;
            constexpr auto storage = Lattice::storage_box;
            constexpr auto bounds  = region == GhostRegion::Full ? storage : active;
            if constexpr (axis == Axis::X) return {{}, {active.extent.y, active.extent.z, 1}};
            if constexpr (axis == Axis::Y) return {{bounds.first.x, 0, 0}, {bounds.extent.x, active.extent.z, 1}};
            return {{bounds.first.x, bounds.first.y, 0}, {bounds.extent.x, bounds.extent.y, 1}};
        }

        template <GhostRegion region>
        static constexpr dim3 blocks(int depth) {
            constexpr auto n = plane<region>().extent;
            return {(n.x + 31u) / 32u, (n.y + 7u) / 8u, static_cast<unsigned>(depth)};
        }

        template <GhostRegion region>
        __device__ static bool thread_index(int layer, int3& index) {
            constexpr auto box = plane<region>();
            const int u = blockIdx.x * 32 + threadIdx.x;
            const int v = blockIdx.y * 8 + threadIdx.y;
            if constexpr (box.extent.x % 32 != 0) if (u >= box.extent.x) return false;
            if constexpr (box.extent.y % 8 != 0) if (v >= box.extent.y) return false;
            if constexpr (axis == Axis::X) index = {layer, u, v};
            if constexpr (axis == Axis::Y) index = {u + box.first.x, layer, v};
            if constexpr (axis == Axis::Z) index = {u + box.first.x, v + box.first.y, layer};
            return true;
        }

        __host__ __device__ static constexpr int wrap(int i) {
            const int r = i % length;
            return r < 0 ? r + length : r;
        }
        __host__ __device__ static float wrap(float coordinate) {
            const float r = fmodf(coordinate, static_cast<float>(length));
            const float wrapped = r < 0.f ? r + length : r;
            return wrapped == length ? 0.f : wrapped;
        }
        __host__ __device__ static constexpr int mirror(int i, Side side) {
            return (side == Side::Low ? 0 : 2 * length) - i - !on_grid;
        }
    };

    namespace detail {
        template <Axis axis, typename T, typename View>
        __global__ void constrain_planes(View field, unsigned mask, T low, T high) {
            using Geometry   = BoundaryAxis<typename View::Lattice, axis>;
            constexpr int channels = sizeof(T) / sizeof(float);
            using Components = cuda::std::array<float, channels>;
            constexpr unsigned all = (1u << channels) - 1;
            const bool upper = (mask & all) == 0 || blockIdx.z != 0;
            int3 index;
            if (!Geometry::template thread_index<GhostRegion::Faces>(upper ? Geometry::length : 0, index)) return;
            const unsigned selected = upper ? mask >> channels : mask & all;
            const T value = upper ? high : low;
            if constexpr (channels == 1) {
                field.store(index, value);
            } else {
                if (selected == all) {
                    field.store(index, value);
                    return;
                }
                auto data = cuda::std::bit_cast<Components>(field.load(index));
                const auto prescribed = cuda::std::bit_cast<Components>(value);
                #pragma unroll
                for (int c = 0; c < channels; ++c) if (selected & (1u << c)) data[c] = prescribed[c];
                field.store(index, cuda::std::bit_cast<T>(data));
            }
        }

        template <Axis axis, GhostRegion region, typename View, typename Rules, typename Values>
        __global__ void fill_planes(View field, Rules boundary, Values values) {
            using Geometry = BoundaryAxis<typename View::Lattice, axis>;
            const int layer = static_cast<int>(blockIdx.z) - Geometry::lower;
            int3 index;
            if (!Geometry::template thread_index<region>(layer < 0 ? layer : Geometry::count + layer, index)) return;
            field.store(index, boundary.template load_ghost<axis, region>(field, index, values));
        }

        template <Axis axis, typename View, typename Maps>
        __global__ void reflect_planes(View field, Maps low, Maps high) {
            using Geometry = BoundaryAxis<typename View::Lattice, axis>;
            const bool upper = blockIdx.z >= Geometry::lower;
            int3 index;
            if (!Geometry::template thread_index<GhostRegion::Faces>(upper ? Geometry::count : -1, index)) return;
            int3 source = index;
            Geometry::component(source) = Geometry::mirror(Geometry::component(index), upper ? Side::High : Side::Low);
            const auto sample = field.load(source);
            using Value = decltype(field.load(source));
            constexpr int channels = sizeof(Value) / sizeof(float);
            auto result = cuda::std::bit_cast<cuda::std::array<float, channels>>(sample);
            #pragma unroll
            for (int c = 0; c < channels; ++c) result[c] = (upper ? high[c] : low[c]).apply(result[c]);
            field.store(index, cuda::std::bit_cast<Value>(result));
        }
    }

    template <typename T = float>
    struct Boundary {
        static constexpr int channels = sizeof(T) / sizeof(float);
        using Components = cuda::std::array<float, channels>;
        using Maps       = cuda::std::array<Affine, channels>;

        BoundaryConditions conditions[channels]{};
        BoundaryValues<Extension> extension{};

        template <typename View, typename Values = BoundaryValues<T>>
        __device__ T load(View field, int3 index, const Values& values) const {
            return extend<2>(field, index, values);
        }

        template <Axis axis, GhostRegion region, typename View, typename Values>
        __device__ T load_ghost(View field, int3 index, const Values& values) const {
            constexpr int dim = static_cast<int>(axis);
            return extend<dim, region == GhostRegion::Full ? 0 : dim, true>(field, index, values);
        }

        template <typename View>
        void apply_constraints(View field, const BoundaryValues<T>& values, cuda::stream_ref stream) const {
            const auto apply = [&]<Axis axis>() {
                using Geometry = BoundaryAxis<typename View::Lattice, axis>;
                if constexpr (Geometry::on_grid && !Geometry::periodic) {
                    T low{}, high{};
                    const unsigned mask = constraint_mask(axis, values, low, high);
                    if (!mask) return;
                    constexpr unsigned all = (1u << channels) - 1;
                    const int depth = (mask & all) && (mask >> channels) ? 2 : 1;
                    const auto blocks = Geometry::template blocks<GhostRegion::Faces>(depth);
                    detail::constrain_planes<axis><<<blocks, dim3(32, 8), 0, stream.get()>>>(field, mask, low, high);
                }
            };
            apply.template operator()<Axis::X>();
            apply.template operator()<Axis::Y>();
            apply.template operator()<Axis::Z>();
        }

        template <GhostRegion region = GhostRegion::Faces, typename View, typename Values = BoundaryValues<T>>
        void fill_ghost(View field, const Values& values, cuda::stream_ref stream) const {
            const auto fill = [&]<Axis axis>() {
                using Geometry = BoundaryAxis<typename View::Lattice, axis>;
                constexpr int depth = Geometry::lower + Geometry::upper;
                if constexpr (depth != 0) {
                    constexpr auto blocks = Geometry::template blocks<region>(depth);
                    if constexpr (region == GhostRegion::Faces && !Geometry::periodic && Geometry::lower <= 1 && Geometry::upper <= 1 && std::same_as<Values, BoundaryValues<T>>) {
                        Maps low{}, high{};
                        constexpr float distance = Geometry::on_grid ? Geometry::spacing : .5f * Geometry::spacing;
                        if ((!Geometry::lower || reflection(axis, Side::Low, Geometry::on_grid, distance, values, low))
                            && (!Geometry::upper || reflection(axis, Side::High, Geometry::on_grid, distance, values, high))) {
                            detail::reflect_planes<axis><<<blocks, dim3(32, 8), 0, stream.get()>>>(field, low, high);
                            return;
                        }
                    }
                    detail::fill_planes<axis, region><<<blocks, dim3(32, 8), 0, stream.get()>>>(field, *this, values);
                }
            };
            fill.template operator()<Axis::X>();
            fill.template operator()<Axis::Y>();
            fill.template operator()<Axis::Z>();
        }

    private:
        unsigned constraint_mask(Axis axis, const BoundaryValues<T>& values, T& low, T& high) const;
        bool reflection(Axis axis, Side side, bool on_grid, float distance, const BoundaryValues<T>& values, Maps& maps) const;

        template <int dim, int first = 0, bool ghost = false, typename View, typename Values>
        __device__ T extend(View field, int3 index, const Values& values) const {
            if constexpr (dim < first) {
                return field.load(index);
            } else {
                constexpr auto axis = static_cast<Axis>(dim);
                using Geometry = BoundaryAxis<typename View::Lattice, axis>;
                int& i = Geometry::component(index);
                if constexpr (Geometry::periodic) {
                    if (static_cast<unsigned>(i) >= Geometry::length) i = Geometry::wrap(i);
                    return extend<dim - 1, first, ghost>(field, index, values);
                } else {
                    constexpr bool single = ghost && Geometry::lower <= Geometry::length && Geometry::upper <= Geometry::length;
                    const bool outside = static_cast<unsigned>(i) >= Geometry::count;
                    Affine maps[channels]{};
                    T constant{};
                    bool fixed = false;
                    while (static_cast<unsigned>(i) >= Geometry::count) {
                        const auto side = i < 0 ? Side::Low : Side::High;
                        const int end   = i < 0 ? 0 : Geometry::count - 1;
                        const auto mode = extension.at(axis, side);
                        if (mode == Extension::Clamp) {
                            i = end;
                            break;
                        }
                        if (mode == Extension::Constant) {
                            constant = values.at(axis, side, index);
                            fixed = true;
                            break;
                        }

                        const int original = i;
                        const auto data    = cuda::std::bit_cast<Components>(values.at(axis, side, index));
                        const int source   = mode == Extension::Linear ? end : Geometry::mirror(i, side);
                        const float distance = .5f * abs(original - source) * Geometry::spacing;
                        bool second = mode == Extension::Linear;
                        if constexpr (Geometry::on_grid) {
                            #pragma unroll
                            for (int c = 0; c < channels; ++c) {
                                const auto rule = conditions[c].at(axis, side);
                                second |= mode == Extension::Constrained && rule.kind == Condition::Robin && rule.b != 0.f;
                            }
                        }
                        Components adjacent{};
                        if (second) {
                            i = mode == Extension::Linear ? (end == 0 ? 1 : end - 1) : end;
                            adjacent = cuda::std::bit_cast<Components>(extend<dim - 1, first, ghost>(field, index, values));
                        }
                        i = source;
                        #pragma unroll
                        for (int c = 0; c < channels; ++c) {
                            Affine map;
                            if (mode == Extension::Odd) map.scale = -1.f;
                            else if (mode == Extension::Linear) {
                                const float depth = abs(original - end);
                                map = {1.f + depth, -depth * adjacent[c]};
                            } else if (mode == Extension::Constrained) {
                                const auto rule = conditions[c].at(axis, side);
                                map = Geometry::on_grid ? rule.affine(distance, data[c], adjacent[c]) : rule.affine(distance, data[c]);
                            }
                            if constexpr (single) maps[c] = map;
                            else {
                                maps[c].bias = maps[c].apply(map.bias);
                                maps[c].scale *= map.scale;
                            }
                        }
                        if constexpr (single) break;
                    }
                    const T sample = fixed ? constant : extend<dim - 1, first, ghost>(field, index, values);
                    if (!outside) return sample;
                    auto result = cuda::std::bit_cast<Components>(sample);
                    #pragma unroll
                    for (int c = 0; c < channels; ++c) result[c] = maps[c].apply(result[c]);
                    return cuda::std::bit_cast<T>(result);
                }
            }
        }
    };
}
#endif
