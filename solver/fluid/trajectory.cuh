#ifndef PYRO_SOLVER_FLUID_TRAJECTORY_CUH
#define PYRO_SOLVER_FLUID_TRAJECTORY_CUH
#include "solver/core/block.cuh"
#include "solver/grid/boundary.cuh"
#include "solver/grid/types.cuh"
#include "solver/numerics/sampling.cuh"
#include "solver/numerics/types.cuh"
#include "types.cuh"
#include <concepts>
#include <cuda/launch>
#include <cuda/std/array>
#include <cuda/stream>
#include <cuda_runtime.h>
#include <type_traits>

namespace pyro {
    enum struct TraceDirection : unsigned char { Forward, Backward };
    enum struct TraceEvent : unsigned char { Interior, WallContact, Inflow, Outflow };

    struct TraceResult {
        float3 point;
        float time;
        TraceEvent event = TraceEvent::Interior;
        Axis axis{};
        Side side{};

        __device__ float4 pack() const {
            if (event == TraceEvent::Interior || event == TraceEvent::WallContact) return {point.x, point.y, point.z, static_cast<float>(event)};
            const int face = 2 * static_cast<int>(axis) + static_cast<int>(side);
            return {axis == Axis::X ? time : point.x, axis == Axis::Y ? time : point.y, axis == Axis::Z ? time : point.z, static_cast<float>((event == TraceEvent::Inflow ? 2 : 8) + face)};
        }

        template <typename Domain, TraceDirection direction>
        __device__ static TraceResult unpack(float4 p) {
            const int code = static_cast<int>(p.w);
            TraceResult result{{p.x, p.y, p.z}, direction == TraceDirection::Forward ? 1.f : 0.f};
            if (code < 2) {
                result.event = static_cast<TraceEvent>(code);
            } else {
                result.event     = code < 8 ? TraceEvent::Inflow : TraceEvent::Outflow;
                result.axis      = static_cast<Axis>((code - (code < 8 ? 2 : 8)) / 2);
                result.side      = static_cast<Side>(code & 1);
                constexpr auto n = Domain::resolution;
                auto& normal     = result.axis == Axis::X ? result.point.x : result.axis == Axis::Y ? result.point.y : result.point.z;
                result.time      = normal;
                normal           = result.side == Side::Low ? 0.f : static_cast<float>(result.axis == Axis::X ? n.x : result.axis == Axis::Y ? n.y : n.z);
            }
            return result;
        }
    };

    template <typename Lattice>
    concept TrajectoryTextureLattice = Lattice::layout == Storage::Array && (Lattice::GhostLayers::lower.x > 0 && Lattice::GhostLayers::lower.y > 0 && Lattice::GhostLayers::lower.z > 0 && Lattice::GhostLayers::upper.x > 0 && Lattice::GhostLayers::upper.y > 0 && Lattice::GhostLayers::upper.z > 0);

    template <typename Field>
    concept TrajectoryTexture = TrajectoryTextureLattice<typename Field::ReadView::Lattice> || TrajectoryTextureLattice<typename Field::X>;

    // A center field has no samples on the physical faces. Each time level
    // carries its own prescribed outward normal speeds for tracing.
    template <typename Read>
    struct CellCarrier {
        using FieldType = typename Read::FieldType;
        Read velocity;
        BoundaryValues<float> normal;
    };

    template <TrajectoryTexture Field>
        requires (Field::vector_layout == VectorLayout::MAC)
    struct TextureCarrier {
        using FieldType = Field;
        using Sampler   = TextureSampler<Field>;
        cuda::std::array<cudaTextureObject_t, 3> textures;
    };

    namespace detail {
        template <Filter filter, typename Domain, typename View>
        concept TraceCarrier = std::same_as<typename View::FieldType::Domain, Domain> && ((View::FieldType::vector_layout == VectorLayout::Cell && std::same_as<View, CellCarrier<typename View::FieldType::ReadView>>) || (View::FieldType::vector_layout == VectorLayout::MAC && (std::same_as<View, typename View::FieldType::ReadView> || (filter == Filter::Trilinear && std::same_as<View, TextureCarrier<typename View::FieldType>>) )));

        template <typename View, typename Domain, bool writable>
        concept EventMap = FieldView<View, writable> && OnGrid<View, Domain> && std::same_as<typename View::FieldType::Value, float4> && std::same_as<typename View::FieldType::Format, FP32x4>;

        template <typename Scheme, TraceDirection direction, Filter filter, typename Write, typename... Frames>
        __global__ void trace_map(Block3D::Config config, Write dst, float dt, Frames... frames) {
            constexpr auto n = Write::Lattice::active_box.extent;
            const int3 index = cuda::gpu_thread.index_as<int>(cuda::grid, config);
            if (!Block3D::contains(index, n)) return;
            constexpr auto site = Write::Lattice::location;
            const auto point    = Scheme::template trace_at<direction, site, filter>(index, dt, frames...);
            dst.store(index, point.pack());
        }
    }

    template <typename GridType, TraceMethod method, int segments>
        requires (segments > 0)
    struct Trajectory {
        using Domain = GridType;

        template <TraceDirection direction, Filter filter, typename Boundary, typename... Frames>
            requires (sizeof...(Frames) == 1 || sizeof...(Frames) == 2) && (detail::TraceCarrier<filter, Domain, Frames> && ...)
        __device__ static TraceResult trace(float3 point, float dt, const Boundary& boundary, const Frames&... frames) {
            const auto velocity = [&](float3 p, float time) {
                const auto position = boundary.template restrict_point<Domain>(p);
                return interpolate(
                    time,
                    [&]<typename Frame>(const Frame& frame) {
                        if constexpr (requires { frame.textures; }) return Frame::Sampler::sample(frame.textures, position);
                        else return boundary.template carrier<filter>(frame, position);
                    },
                    frames...);
            };
            TraceResult result{point, direction == TraceDirection::Forward ? 1.f : 0.f};
            constexpr bool forward = direction == TraceDirection::Forward;
            constexpr auto inv     = Domain::inverse_spacing;
            const float h          = dt * (forward ? 1.f / segments : -1.f / segments);
            const float3 scale{h * inv.x, h * inv.y, h * inv.z};
            const auto increment = [&](float3 v) { return float3{v.x * scale.x, v.y * scale.y, v.z * scale.z}; };
            const auto shift     = [](float3 p, float3 k, float a) { return float3{fmaf(a, k.x, p.x), fmaf(a, k.y, p.y), fmaf(a, k.z, p.z)}; };

            for (int j = 0; j < segments; ++j) {
                const auto time     = [&](float c) { return (forward ? j + c : (segments - j) - c) / segments; };
                const auto previous = point;
                const auto k1       = increment(velocity(point, time(0.f)));
                if constexpr (method == TraceMethod::Euler) {
                    point = shift(point, k1, 1.f);
                } else if constexpr (method == TraceMethod::Heun) {
                    const auto k2 = increment(velocity(shift(point, k1, 1.f), time(1.f)));
                    point         = shift(point, {k1.x + k2.x, k1.y + k2.y, k1.z + k2.z}, .5f);
                } else {
                    const auto k2 = increment(velocity(shift(point, k1, .5f), time(.5f)));
                    if constexpr (method == TraceMethod::Midpoint) {
                        point = shift(point, k2, 1.f);
                    } else if constexpr (method == TraceMethod::Kutta3) {
                        const float3 stage{2.f * k2.x - k1.x, 2.f * k2.y - k1.y, 2.f * k2.z - k1.z};
                        const auto k3 = increment(velocity(shift(point, stage, 1.f), time(1.f)));
                        point         = shift(point, {k1.x + 4.f * k2.x + k3.x, k1.y + 4.f * k2.y + k3.y, k1.z + 4.f * k2.z + k3.z}, 1.f / 6.f);
                    } else if constexpr (method == TraceMethod::RK4) {
                        const auto k3 = increment(velocity(shift(point, k2, .5f), time(.5f)));
                        const auto k4 = increment(velocity(shift(point, k3, 1.f), time(1.f)));
                        point         = shift(point, {k1.x + 2.f * (k2.x + k3.x) + k4.x, k1.y + 2.f * (k2.y + k3.y) + k4.y, k1.z + 2.f * (k2.z + k3.z) + k4.z}, 1.f / 6.f);
                    }
                }
                if (boundary.template intersect<Domain, direction>(previous, point, time(0.f), time(1.f), velocity, result)) return result;
            }
            result.point = point;
            return result;
        }

        template <TraceDirection direction, Location site, Filter filter, typename Boundary, typename... Frames>
        __device__ static TraceResult trace_at(int3 index, float dt, const Boundary& boundary, const Frames&... frames) {
            return trace<direction, filter>(Domain::template index_to_grid<site>(index), dt, boundary, frames...);
        }

        template <TraceDirection direction, Filter filter, typename View, typename Write, typename Boundary>
            requires detail::TraceCarrier<filter, Domain, View> && detail::EventMap<Write, Domain, true>
        static void map(View velocity, Write dst, const Boundary& boundary, float dt, cuda::stream_ref stream) {
            cuda::launch(stream, map_config<Write>, detail::trace_map<Trajectory, direction, filter, Write, Boundary, View>, dst, dt, boundary, velocity);
        }

        template <TraceDirection direction, Filter filter, typename Current, typename Next, typename Write, typename Boundary>
            requires detail::TraceCarrier<filter, Domain, Current> && detail::TraceCarrier<filter, Domain, Next> && detail::EventMap<Write, Domain, true>
        static void map(Current current, Next next, Write dst, const Boundary& boundary, float dt, cuda::stream_ref stream) {
            cuda::launch(stream, map_config<Write>, detail::trace_map<Trajectory, direction, filter, Write, Boundary, Current, Next>, dst, dt, boundary, current, next);
        }

    private:
        template <typename Write>
        static constexpr auto map_config = Block3D::config(Write::Lattice::active_box.extent);

        template <typename Read, typename View, typename... Next>
        __device__ static float3 interpolate(float time, const Read& read, const View& current, const Next&... next) {
            if constexpr (sizeof...(Next) == 0) return read(current);
            else {
                if (time == 0.f) return read(current);
                if (time == 1.f) return read(next...);
                const auto a = read(current);
                const auto b = read(next...);
                return {fmaf(time, b.x - a.x, a.x), fmaf(time, b.y - a.y, a.y), fmaf(time, b.z - a.z, a.z)};
            }
        }
    };
}
#endif
