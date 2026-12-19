#ifndef PYRO_SOLVER_FLUID_ADVECTION_BOUNDARY_CUH
#define PYRO_SOLVER_FLUID_ADVECTION_BOUNDARY_CUH
#include "flow_boundary.cuh"
#include "solver/grid/types.cuh"
#include "solver/numerics/types.cuh"
#include "trajectory.cuh"
#include <array>
#include <bit>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cuda/std/array>
#include <cuda/std/bit>
#include <type_traits>

namespace pyro {
    template <typename T>
    struct AdvectionValues {
        BoundaryValues<T> current, next;

        AdvectionValues interval(float from, float to) const {
            const auto sample = [&](float time) {
                if (time == 0.f) return current;
                if (time == 1.f) return next;
                const auto mix = [&](T x, T y) {
                    auto a       = std::bit_cast<std::array<float, sizeof(T) / sizeof(float)>>(x);
                    const auto b = std::bit_cast<std::array<float, sizeof(T) / sizeof(float)>>(y);
                    for (std::size_t i = 0; i < a.size(); ++i) a[i] = std::lerp(a[i], b[i], time);
                    return std::bit_cast<T>(a);
                };
                return BoundaryValues<T>{mix(current.x_low, next.x_low), mix(current.x_high, next.x_high), mix(current.y_low, next.y_low), mix(current.y_high, next.y_high), mix(current.z_low, next.z_low), mix(current.z_high, next.z_high)};
            };
            return {sample(from), sample(to)};
        }

        __device__ T at(Axis axis, Side side, float time) const {
            const auto a = cuda::std::bit_cast<cuda::std::array<float, sizeof(T) / sizeof(float)>>(current.at(axis, side));
            const auto b = cuda::std::bit_cast<cuda::std::array<float, sizeof(T) / sizeof(float)>>(next.at(axis, side));
            cuda::std::array<float, sizeof(T) / sizeof(float)> result;
#pragma unroll
            for (int i = 0; i < static_cast<int>(a.size()); ++i) result[i] = time == 1.f ? b[i] : fmaf(time, b[i] - a[i], a[i]);
            return cuda::std::bit_cast<T>(result);
        }
    };

    template <bool velocity>
    struct AdvectionBoundary : FlowBoundary {
        static constexpr bool transports_velocity = velocity;
        constexpr explicit AdvectionBoundary(const FlowConditions& conditions)
            : FlowBoundary(conditions) {}

        template <typename T, Axis component>
        constexpr Boundary<T> extension() const {
            Boundary<T> rules{};
            const auto mode = [&](Axis axis, Side side) {
                if (!(walls & FlowFace::bit(axis, side))) return Extension::Clamp;
                if constexpr (!velocity) return Extension::Even;
                if constexpr (std::same_as<T, float>) return axis == component ? Extension::Odd : Extension::Even;
                return Extension::Constrained;
            };
            rules.extension = {mode(Axis::X, Side::Low), mode(Axis::X, Side::High), mode(Axis::Y, Side::Low), mode(Axis::Y, Side::High), mode(Axis::Z, Side::Low), mode(Axis::Z, Side::High)};
            if constexpr (velocity && std::same_as<T, float3>) {
                rules.conditions[0].x_low = rules.conditions[0].x_high = {Condition::Dirichlet};
                rules.conditions[1].y_low = rules.conditions[1].y_high = {Condition::Dirichlet};
                rules.conditions[2].z_low = rules.conditions[2].z_high = {Condition::Dirichlet};
            }
            return rules;
        }

        template <typename Domain>
        __device__ static float3 restrict_point(float3 p) {
            constexpr auto n = Domain::resolution;
            p.x              = fminf(fmaxf(p.x, 0.f), n.x);
            p.y              = fminf(fmaxf(p.y, 0.f), n.y);
            p.z              = fminf(fmaxf(p.z, 0.f), n.z);
            return p;
        }

        template <typename Domain, TraceDirection direction, typename Read>
        __device__ bool intersect(float3 start, float3& end, float t0, float t1, const Read& read, TraceResult& result) const {
            constexpr auto n = Domain::resolution;
            float fraction   = 2.f;
            const auto test  = [&]<Axis axis>(float a, float b, float length) {
                if (!((b <= 0.f && b < a) || (b >= length && b > a))) return;
                const auto side = b <= 0.f ? Side::Low : Side::High;
                if (walls & FlowFace::bit(axis, side)) {
                    result.event = TraceEvent::WallContact;
                    return;
                }
                const float lambda = ((side == Side::Low ? 0.f : length) - a) / (b - a);
                if (lambda < fraction) {
                    fraction    = lambda;
                    result.axis = axis;
                    result.side = side;
                }
            };
            test.template operator()<Axis::X>(start.x, end.x, n.x);
            test.template operator()<Axis::Y>(start.y, end.y, n.y);
            test.template operator()<Axis::Z>(start.z, end.z, n.z);
            if (fraction > 1.f) {
                end = restrict_point<Domain>(end);
                return false;
            }
            auto p       = restrict_point<Domain>({fmaf(fraction, end.x - start.x, start.x), fmaf(fraction, end.y - start.y, start.y), fmaf(fraction, end.z - start.z, start.z)});
            auto& normal = result.axis == Axis::X ? p.x : result.axis == Axis::Y ? p.y : p.z;
            normal       = result.side == Side::Low ? 0.f : static_cast<float>(result.axis == Axis::X ? n.x : result.axis == Axis::Y ? n.y : n.z);
            result.point = p;
            result.time  = fmaf(fraction, t1 - t0, t0);
            result.event = TraceEvent::Outflow;
            if constexpr (direction == TraceDirection::Backward) {
                const auto v  = read(p, result.time);
                const float u = result.axis == Axis::X ? v.x : result.axis == Axis::Y ? v.y : v.z;
                if (result.side == Side::Low ? u > 0.f : u < 0.f) result.event = TraceEvent::Inflow;
            }
            return true;
        }

        template <Axis component, bool vector = velocity, typename View, typename Inspect>
        __device__ auto load(View field, int3 index, const Inspect& inspect) const {
            unsigned reflected = 0;
            const auto fold    = [&]<Axis axis>() {
                using Geometry = BoundaryAxis<typename View::Lattice, axis>;
                int& i         = Geometry::component(index);
                while (static_cast<unsigned>(i) >= Geometry::count) {
                    const auto side = i < 0 ? Side::Low : Side::High;
                    if (!(walls & FlowFace::bit(axis, side))) {
                        i = i < 0 ? 0 : Geometry::count - 1;
                        break;
                    }
                    i = Geometry::mirror(i, side);
                    if constexpr (vector) reflected ^= Geometry::bit;
                }
            };
            fold.template operator()<Axis::X>();
            fold.template operator()<Axis::Y>();
            fold.template operator()<Axis::Z>();
            if constexpr (!std::is_null_pointer_v<Inspect>) inspect(index);
            auto value = field.load(index);
            if constexpr (vector && std::same_as<typename View::FieldType::Value, float3>) {
                if (reflected & 1u) value.x = -value.x;
                if (reflected & 2u) value.y = -value.y;
                if (reflected & 4u) value.z = -value.z;
            } else if constexpr (vector) {
                if (reflected & (1u << static_cast<int>(component))) value = -value;
            }
            return value;
        }

        template <Filter filter, Axis component, bool vector, typename View, typename Inspect>
        __device__ auto sample(View field, float3 point, const Inspect& inspect) const {
            constexpr auto n = View::Lattice::active_box.extent;
            const auto p     = View::Lattice::Domain::template grid_to_index<View::Lattice::location>(point);
            const typename Sampler<filter, true>::Stencil stencil{p, n};
            if constexpr (std::is_null_pointer_v<Inspect>) {
                if (stencil.interior(n)) return stencil.evaluate([&](int3 i) { return field.load(i); });
                return stencil.evaluate([&](int3 i) { return load<component, vector>(field, i, nullptr); });
            } else {
                const auto active = [](float coordinate, int i) { return coordinate != floorf(coordinate) || coordinate == i; };
                const auto used   = [&](int3 i) {
                    if constexpr (filter == Filter::Nearest) return true;
                    else return active(p.x, i.x) && active(p.y, i.y) && active(p.z, i.z);
                };
                if (stencil.interior(n)) {
                    return stencil.evaluate([&](int3 i) {
                        if (used(i)) inspect(i);
                        return field.load(i);
                    });
                }
                return stencil.evaluate([&](int3 i) {
                    return load<component, vector>(field, i, [&](int3 j) {
                        if (used(i)) inspect(j);
                    });
                });
            }
        }

        template <Filter filter, typename View>
        __device__ float3 carrier(View field, float3 point) const {
            if constexpr (View::FieldType::vector_layout == VectorLayout::Cell) {
                auto v = sample<filter, Axis::X, true>(field.velocity, point, nullptr);
                // Interpolate the last half-cell to the prescribed face.
                constexpr auto n  = View::FieldType::Domain::resolution;
                const auto normal = [&](Axis axis, float p, float extent, float& u) {
                    const Side side      = p < .5f ? Side::Low : Side::High;
                    const float distance = side == Side::Low ? p : extent - p;
                    const unsigned bit   = FlowFace::bit(axis, side);
                    if (distance >= .5f || !(fixed & bit)) return;
                    // Interpolating filters already impose odd reflection at a wall.
                    if constexpr (filter != Filter::Nearest)
                        if (walls & bit) return;
                    const float speed = walls & bit ? 0.f : FlowFace::normal_sign(side) * field.normal.at(axis, side);
                    u                 = fmaf(2.f * distance, u - speed, speed);
                };
                normal(Axis::X, point.x, n.x, v.x);
                normal(Axis::Y, point.y, n.y, v.y);
                normal(Axis::Z, point.z, n.z, v.z);
                return v;
            } else return {sample<filter, Axis::X, true>(field.x, point, nullptr), sample<filter, Axis::Y, true>(field.y, point, nullptr), sample<filter, Axis::Z, true>(field.z, point, nullptr)};
        }

        template <Axis component, typename Lattice, typename T>
        __device__ T constrain(int3 index, T value) const {
            if constexpr (velocity) {
                const auto zero = [&]<Axis axis>() {
                    using Geometry = FieldAxis<Lattice, axis>;
                    if constexpr (Geometry::on_grid && (std::same_as<T, float3> || component == axis)) {
                        const int i = Geometry::component(index);
                        if ((i == 0 && (walls & FlowFace::bit(axis, Side::Low))) || (i == Geometry::length && (walls & FlowFace::bit(axis, Side::High)))) {
                            if constexpr (std::same_as<T, float3>) Geometry::component(value) = 0.f;
                            else value = 0.f;
                        }
                    }
                };
                zero.template operator()<Axis::X>();
                zero.template operator()<Axis::Y>();
                zero.template operator()<Axis::Z>();
            }
            return value;
        }
    };
}
#endif
