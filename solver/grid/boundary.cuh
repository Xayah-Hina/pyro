#ifndef PYRO_SOLVER_GRID_BOUNDARY_CUH
#define PYRO_SOLVER_GRID_BOUNDARY_CUH
#include "field.cuh"
#include "grid.cuh"
#include "types.cuh"
#include <concepts>
#include <cuda/cmath>
#include <cuda/launch>
#include <cuda/std/array>
#include <cuda/std/bit>
#include <cuda/stream>
#include <cuda_runtime.h>

namespace pyro {
    enum struct Side : unsigned char { Low, High };
    enum struct Extension : unsigned char { Constrained, Constant, Clamp, Even, Odd, Linear };
    enum struct GhostRegion : unsigned char { Faces, Full };

    struct Affine {
        float scale = 1.f;
        float bias  = 0.f;

        __host__ __device__ float apply(float value) const { return fmaf(scale, value, bias); }
    };

    struct FaceCondition {
        Condition kind = Condition::Neumann;
        float a        = 1.f;
        float b        = 1.f;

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

        static BoundaryValues generate(const auto& face) { return {face(0), face(1), face(2), face(3), face(4), face(5)}; }

        __host__ __device__ constexpr T at(Axis axis, Side side) const {
            if (axis == Axis::X) return side == Side::Low ? x_low : x_high;
            if (axis == Axis::Y) return side == Side::Low ? y_low : y_high;
            return side == Side::Low ? z_low : z_high;
        }
    };

    using BoundaryConditions = BoundaryValues<FaceCondition>;

    template <typename Lattice, Axis axis>
    struct BoundaryAxis : FieldAxis<Lattice, axis> {
        static constexpr auto block   = cuda::block_dims<32, 8>();
        static constexpr auto threads = cuda::gpu_thread.dims(cuda::block, cuda::make_hierarchy(block));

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
        static constexpr auto config(int depth) {
            constexpr auto n = plane<region>().extent;
            const dim3 grid{cuda::ceil_div(n.x, threads.x), cuda::ceil_div(n.y, threads.y), static_cast<unsigned>(depth)};
            return cuda::make_config(cuda::grid_dims(grid), block);
        }

        template <GhostRegion region>
        __device__ static bool thread_index(int layer, int3& index) {
            constexpr auto box = plane<region>();
            const auto p       = cuda::gpu_thread.index_as<int>(cuda::grid);
            const int u        = p.x;
            const int v        = p.y;
            if constexpr (box.extent.x % threads.x != 0)
                if (u >= box.extent.x) return false;
            if constexpr (box.extent.y % threads.y != 0)
                if (v >= box.extent.y) return false;
            if constexpr (axis == Axis::X) index = {layer, u, v};
            if constexpr (axis == Axis::Y) index = {u + box.first.x, layer, v};
            if constexpr (axis == Axis::Z) index = {u + box.first.x, v + box.first.y, layer};
            return true;
        }

        __host__ __device__ static constexpr int mirror(int i, Side side) { return (side == Side::Low ? 0 : 2 * BoundaryAxis::length) - i - !BoundaryAxis::on_grid; }
    };

    namespace detail {
        template <Axis axis, typename T, typename View>
        __global__ void constrain_planes(View field, unsigned mask, T low, T high) {
            constexpr int channels = sizeof(T) / sizeof(float);
            constexpr unsigned all = (1u << channels) - 1;
            const bool upper       = (mask & all) == 0 || cuda::block.index(cuda::grid).z != 0;
            int3 index;
            if (!BoundaryAxis<typename View::Lattice, axis>::template thread_index<GhostRegion::Faces>(upper ? BoundaryAxis<typename View::Lattice, axis>::length : 0, index)) return;
            const unsigned selected = upper ? mask >> channels : mask & all;
            const T value           = upper ? high : low;
            if constexpr (channels == 1) {
                field.store(index, value);
            } else {
                if (selected == all) {
                    field.store(index, value);
                    return;
                }
                auto data             = cuda::std::bit_cast<cuda::std::array<float, channels>>(field.load(index));
                const auto prescribed = cuda::std::bit_cast<cuda::std::array<float, channels>>(value);
#pragma unroll
                for (int c = 0; c < channels; ++c)
                    if (selected & (1u << c)) data[c] = prescribed[c];
                field.store(index, cuda::std::bit_cast<T>(data));
            }
        }

        template <Axis axis, GhostRegion region, typename View, typename Rules, typename Values>
        __global__ void fill_planes(View field, Rules boundary, Values values) {
            const int layer = cuda::block.index_as<int>(cuda::grid).z - BoundaryAxis<typename View::Lattice, axis>::lower;
            int3 index;
            if (!BoundaryAxis<typename View::Lattice, axis>::template thread_index<region>(layer < 0 ? layer : BoundaryAxis<typename View::Lattice, axis>::count + layer, index)) return;
            field.store(index, boundary.template load_ghost<axis, region>(field, index, values));
        }

        template <Axis axis, typename View, typename Maps>
        __global__ void reflect_planes(View field, Maps low, Maps high) {
            using Geometry   = BoundaryAxis<typename View::Lattice, axis>;
            const bool upper = cuda::block.index(cuda::grid).z >= Geometry::lower;
            int3 index;
            if (!Geometry::template thread_index<GhostRegion::Faces>(upper ? Geometry::count : -1, index)) return;
            int3 source                 = index;
            Geometry::component(source) = Geometry::mirror(Geometry::component(index), upper ? Side::High : Side::Low);
            const auto sample           = field.load(source);
            constexpr int channels      = sizeof(sample) / sizeof(float);
            auto result                 = cuda::std::bit_cast<cuda::std::array<float, channels>>(sample);
#pragma unroll
            for (int c = 0; c < channels; ++c) result[c] = (upper ? high[c] : low[c]).apply(result[c]);
            field.store(index, cuda::std::bit_cast<decltype(field.load(source))>(result));
        }
    }

    template <typename T>
    struct Boundary {
        static constexpr int channels = sizeof(T) / sizeof(float);

        BoundaryConditions conditions[channels]{};
        BoundaryValues<Extension> extension{};

        template <typename View, typename Values>
        __device__ T load(View field, int3 index, const Values& values) const {
            return extend<2, 0, false>(field, index, values);
        }

        template <Axis axis, GhostRegion region, typename View, typename Values>
        __device__ T load_ghost(View field, int3 index, const Values& values) const {
            constexpr int dim = static_cast<int>(axis);
            return extend<dim, region == GhostRegion::Full ? 0 : dim, true>(field, index, values);
        }

        template <typename View>
        void apply_constraints(View field, const BoundaryValues<T>& values, cuda::stream_ref stream) const {
            const auto apply = [&]<Axis axis>() {
                if constexpr (BoundaryAxis<typename View::Lattice, axis>::on_grid) {
                    T low{}, high{};
                    const unsigned mask = constraint_mask(axis, values, low, high);
                    if (!mask) return;
                    constexpr unsigned all = (1u << channels) - 1;
                    const int depth        = (mask & all) && (mask >> channels) ? 2 : 1;
                    const auto config      = BoundaryAxis<typename View::Lattice, axis>::template config<GhostRegion::Faces>(depth);
                    cuda::launch(stream, config, detail::constrain_planes<axis, T, View>, field, mask, low, high);
                }
            };
            apply.template operator()<Axis::X>();
            apply.template operator()<Axis::Y>();
            apply.template operator()<Axis::Z>();
        }

        template <GhostRegion region, typename View, typename Values>
        void fill_ghost(View field, const Values& values, cuda::stream_ref stream) const {
            const auto fill = [&]<Axis axis, typename Provider>(const Provider& data) {
                using Geometry      = BoundaryAxis<typename View::Lattice, axis>;
                constexpr int depth = Geometry::lower + Geometry::upper;
                if constexpr (depth != 0) {
                    constexpr auto config = Geometry::template config<region>(depth);
                    if constexpr (region == GhostRegion::Faces && Geometry::lower <= 1 && Geometry::upper <= 1 && std::same_as<Provider, BoundaryValues<T>>) {
                        cuda::std::array<Affine, channels> low{}, high{};
                        constexpr float distance = Geometry::on_grid ? Geometry::spacing : .5f * Geometry::spacing;
                        if ((!Geometry::lower || reflection(axis, Side::Low, Geometry::on_grid, distance, data, low)) && (!Geometry::upper || reflection(axis, Side::High, Geometry::on_grid, distance, data, high))) {
                            cuda::launch(stream, config, detail::reflect_planes<axis, View, decltype(low)>, field, low, high);
                            return;
                        }
                    }
                    cuda::launch(stream, config, detail::fill_planes<axis, region, View, Boundary, Provider>, field, *this, data);
                }
            };
            fill.template operator()<Axis::X>(values);
            fill.template operator()<Axis::Y>(values);
            fill.template operator()<Axis::Z>(values);
        }

    private:
        unsigned constraint_mask(Axis axis, const BoundaryValues<T>& values, T& low, T& high) const {
            unsigned mask = 0;
            auto lo       = cuda::std::bit_cast<cuda::std::array<float, channels>>(values.at(axis, Side::Low));
            auto hi       = cuda::std::bit_cast<cuda::std::array<float, channels>>(values.at(axis, Side::High));
            for (int c = 0; c < channels; ++c) {
                const auto lower = conditions[c].at(axis, Side::Low);
                const auto upper = conditions[c].at(axis, Side::High);
                if (lower.prescribed()) {
                    mask |= 1u << c;
                    if (lower.kind == Condition::Robin) lo[c] /= lower.a;
                }
                if (upper.prescribed()) {
                    mask |= 1u << (channels + c);
                    if (upper.kind == Condition::Robin) hi[c] /= upper.a;
                }
            }
            low  = cuda::std::bit_cast<T>(lo);
            high = cuda::std::bit_cast<T>(hi);
            return mask;
        }

        bool reflection(Axis axis, Side side, bool on_grid, float distance, const BoundaryValues<T>& values, cuda::std::array<Affine, channels>& maps) const {
            const auto mode = extension.at(axis, side);
            if (mode != Extension::Constrained && mode != Extension::Even && mode != Extension::Odd) return false;
            const auto data = cuda::std::bit_cast<cuda::std::array<float, channels>>(values.at(axis, side));
            for (int c = 0; c < channels; ++c) {
                if (mode == Extension::Constrained) {
                    const auto rule = conditions[c].at(axis, side);
                    if (on_grid && rule.kind == Condition::Robin && rule.b != 0.f) return false;
                    maps[c] = rule.affine(distance, data[c]);
                } else maps[c] = {mode == Extension::Even ? 1.f : -1.f, 0.f};
            }
            return true;
        }

        template <int dim, int first, bool ghost, typename View, typename Values>
        __device__ T extend(View field, int3 index, const Values& values) const {
            if constexpr (dim < first) {
                return field.load(index);
            } else {
                constexpr auto axis   = static_cast<Axis>(dim);
                using Geometry        = BoundaryAxis<typename View::Lattice, axis>;
                int& i                = Geometry::component(index);
                constexpr bool single = ghost && Geometry::lower <= Geometry::length && Geometry::upper <= Geometry::length;
                const bool outside    = static_cast<unsigned>(i) >= Geometry::count;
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
                    const auto prescribed = [&] {
                        if constexpr (std::same_as<Values, BoundaryValues<T>>) return values.at(axis, side);
                        else return values.at(axis, side, index);
                    }();
                    if (mode == Extension::Constant) {
                        constant = prescribed;
                        fixed    = true;
                        break;
                    }

                    const int original   = i;
                    const auto data      = cuda::std::bit_cast<cuda::std::array<float, channels>>(prescribed);
                    const int source     = mode == Extension::Linear ? end : Geometry::mirror(i, side);
                    const float distance = .5f * abs(original - source) * Geometry::spacing;
                    bool second          = mode == Extension::Linear;
                    if constexpr (Geometry::on_grid) {
#pragma unroll
                        for (int c = 0; c < channels; ++c) {
                            const auto rule = conditions[c].at(axis, side);
                            second |= mode == Extension::Constrained && rule.kind == Condition::Robin && rule.b != 0.f;
                        }
                    }

                    cuda::std::array<float, channels> adjacent{};
                    if (second) {
                        i        = mode == Extension::Linear ? (end == 0 ? 1 : end - 1) : end;
                        adjacent = cuda::std::bit_cast<cuda::std::array<float, channels>>(extend<dim - 1, first, ghost>(field, index, values));
                    }
                    i = source;

#pragma unroll
                    for (int c = 0; c < channels; ++c) {
                        Affine map;
                        if (mode == Extension::Odd) map.scale = -1.f;
                        else if (mode == Extension::Linear) {
                            const float depth = abs(original - end);
                            map               = {1.f + depth, -depth * adjacent[c]};
                        } else if (mode == Extension::Constrained) {
                            const auto rule = conditions[c].at(axis, side);
                            map             = Geometry::on_grid ? rule.affine(distance, data[c], adjacent[c]) : rule.affine(distance, data[c]);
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
                auto result = cuda::std::bit_cast<cuda::std::array<float, channels>>(sample);
#pragma unroll
                for (int c = 0; c < channels; ++c) result[c] = maps[c].apply(result[c]);
                return cuda::std::bit_cast<T>(result);
            }
        }
    };
}
#endif
