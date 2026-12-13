#ifndef PYRO_NUMERICS_TRAJECTORY_CUH
#define PYRO_NUMERICS_TRAJECTORY_CUH
#include "sampling.cuh"
#include "transfer.cuh"
#include <concepts>
#include <cuda/std/array>
#include <cuda/stream>
#include <cuda_runtime.h>
#include <type_traits>

namespace pyro {
    enum struct TraceMethod : unsigned char { Euler, Midpoint, Heun, Kutta3, RK4 };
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
            return {axis == Axis::X ? time : point.x, axis == Axis::Y ? time : point.y, axis == Axis::Z ? time : point.z,
                    static_cast<float>((event == TraceEvent::Inflow ? 2 : 8) + face)};
        }

        template <typename Domain, TraceDirection direction>
        __device__ static TraceResult unpack(float4 p) {
            const int code = static_cast<int>(p.w);
            TraceResult result{{p.x, p.y, p.z}, direction == TraceDirection::Forward ? 1.f : 0.f};
            if (code < 2) {
                result.event = static_cast<TraceEvent>(code);
            } else {
                result.event = code < 8 ? TraceEvent::Inflow : TraceEvent::Outflow;
                result.axis = static_cast<Axis>((code - (code < 8 ? 2 : 8)) / 2);
                result.side = static_cast<Side>(code & 1);
                constexpr auto n = Domain::resolution;
                auto& normal = result.axis == Axis::X ? result.point.x : result.axis == Axis::Y ? result.point.y : result.point.z;
                result.time = normal;
                normal = result.side == Side::Low ? 0.f : static_cast<float>(result.axis == Axis::X ? n.x : result.axis == Axis::Y ? n.y : n.z);
            }
            return result;
        }
    };

    template <typename Lattice>
    concept TrajectoryTextureLattice = Lattice::layout == Storage::Array && (Lattice::periodic == PeriodicAxes::XYZ
                                    || (Lattice::GhostLayers::lower.x > 0 && Lattice::GhostLayers::lower.y > 0 && Lattice::GhostLayers::lower.z > 0
                                     && Lattice::GhostLayers::upper.x > 0 && Lattice::GhostLayers::upper.y > 0 && Lattice::GhostLayers::upper.z > 0));

    template <typename Field>
    concept TrajectoryTexture = TrajectoryTextureLattice<typename Field::ReadView::Lattice> || TrajectoryTextureLattice<typename Field::X>;

    template <TrajectoryTexture Field>
        requires std::same_as<typename Field::Value, float3>
    struct TextureVelocity {
        using FieldType = Field;
        using Sampler = TextureSampler<Field, Field::periodic == PeriodicAxes::XYZ ? TextureAddress::Wrap : TextureAddress::Ghost>;
        std::conditional_t<Sampler::planar, cuda::std::array<cudaTextureObject_t, 3>, cudaTextureObject_t> textures;
    };

    namespace detail {
        template <Filter filter, typename Domain, typename View, PeriodicAxes axes = PeriodicAxes::XYZ>
        concept TraceVelocity = std::same_as<typename View::FieldType::Domain, Domain>
                             && std::same_as<typename View::FieldType::Value, float3>
                             && (View::FieldType::periodic == axes)
                             && (axes == PeriodicAxes::XYZ || View::FieldType::vector_layout == VectorLayout::MAC)
                             && (std::same_as<View, typename View::FieldType::ReadView>
                                 || (filter == Filter::Trilinear && std::same_as<View, TextureVelocity<typename View::FieldType>>));

        template <typename View, typename Domain, bool writable>
        concept TraceCoordinate = std::same_as<View, typename View::FieldType::template View<writable>>
                               && std::same_as<typename View::Lattice::Domain, Domain>
                               && (View::Lattice::periodic == PeriodicAxes::XYZ);

        template <typename View, typename Domain, bool writable = true>
        concept TraceMap = (TraceCoordinate<View, Domain, writable> && (std::same_as<typename View::Lattice::Format, FP32x4>
                             || (std::same_as<typename View::Lattice::Format, FP32> && std::same_as<typename View::FieldType::Value, float3>)))
                        || (std::same_as<View, cuda::std::array<typename View::value_type, 3>>
                             && TraceCoordinate<typename View::value_type, Domain, writable>
                             && std::same_as<typename View::value_type::FieldType::Format, FP32>);

        template <typename View, typename Domain, PeriodicAxes axes, bool writable>
        concept EventMap = (axes != PeriodicAxes::XYZ) && std::same_as<typename View::FieldType::Domain, Domain>
                        && (View::FieldType::periodic == axes) && std::same_as<typename View::FieldType::Format, FP32x4>
                        && std::same_as<View, typename View::FieldType::template View<writable>>;

        inline constexpr dim3 trajectory_threads{32, 4, 2};

        template <typename Scheme, TraceDirection direction, Filter filter, typename Write, typename... Frames>
        __global__ void trace_map(Write dst, float dt, Frames... frames) {
            constexpr auto n = [] {
                if constexpr (requires { typename Write::value_type; }) return Write::value_type::Lattice::active_box.extent;
                else return Write::Lattice::active_box.extent;
            }();
            constexpr auto block = trajectory_threads;
            const int i = blockIdx.x * block.x + threadIdx.x;
            const int j = blockIdx.y * block.y + threadIdx.y;
            const int k = blockIdx.z * block.z + threadIdx.z;
            if constexpr (n.x % block.x != 0) if (i >= n.x) return;
            if constexpr (n.y % block.y != 0) if (j >= n.y) return;
            if constexpr (n.z % block.z != 0) if (k >= n.z) return;
            const int3 index{i, j, k};
            if constexpr (requires { typename Write::value_type; }) {
                constexpr auto site = Write::value_type::Lattice::location;
                const auto point = Scheme::template trace_at<direction, site, filter>(index, dt, frames...);
                dst[0].store(index, point.x);
                dst[1].store(index, point.y);
                dst[2].store(index, point.z);
            } else {
                constexpr auto site = Write::Lattice::location;
                const auto point = Scheme::template trace_at<direction, site, filter>(index, dt, frames...);
                if constexpr (Write::FieldType::periodic != PeriodicAxes::XYZ) dst.store(index, point.pack());
                else if constexpr (std::same_as<typename Write::FieldType::Value, float4>) dst.store(index, {point.x, point.y, point.z, 0.f});
                else dst.store(index, point);
            }
        }
    }

    template <typename GridType, TraceMethod method, int segments = 1>
        requires (segments > 0)
    struct Trajectory {
        using Domain = GridType;

        template <TraceDirection direction, typename Velocity>
        __device__ static float3 integrate(float3 point, float dt, const Velocity& velocity) {
            constexpr float start = direction == TraceDirection::Forward ? 0.f : 1.f;
            return advance<direction>(point, dt, velocity(point, start), velocity);
        }

        template <TraceDirection direction, Filter filter, typename... Frames>
            requires (sizeof...(Frames) == 1 || sizeof...(Frames) == 2) && (detail::TraceVelocity<filter, Domain, Frames> && ...)
        __device__ static float3 trace(float3 point, float dt, const Frames&... frames) {
            return integrate<direction>(point, dt, [&](float3 p, float time) { return sample<filter>(p, time, frames...); });
        }

        template <TraceDirection direction, Location site, Filter filter, typename... Frames>
            requires (sizeof...(Frames) == 1 || sizeof...(Frames) == 2) && (detail::TraceVelocity<filter, Domain, Frames> && ...)
        __device__ static float3 trace_at(int3 index, float dt, const Frames&... frames) {
            const auto point = Domain::template index_to_grid<site>(index);
            if constexpr (filter == Filter::Trilinear || filter == Filter::CatmullRom) {
                constexpr float start = direction == TraceDirection::Forward ? 0.f : 1.f;
                const auto first = sample<filter, site>(index, start, frames...);
                return advance<direction>(point, dt, first, [&](float3 p, float time) { return sample<filter>(p, time, frames...); });
            } else return trace<direction, filter>(point, dt, frames...);
        }

        template <TraceDirection direction, Filter filter, typename Boundary, typename... Frames>
            requires (sizeof...(Frames) == 1 || sizeof...(Frames) == 2) && (Boundary::periodic != PeriodicAxes::XYZ)
                  && (detail::TraceVelocity<filter, Domain, Frames, Boundary::periodic> && ...)
        __device__ static TraceResult trace(float3 point, float dt, const Boundary& boundary, const Frames&... frames) {
            const auto velocity = [&](float3 p, float time) {
                const auto position = boundary.template restrict_point<Domain>(p);
                return interpolate(time, [&](const auto& frame) {
                    if constexpr (requires { frame.textures; }) {
                        using Frame = std::remove_cvref_t<decltype(frame)>;
                        return Frame::Sampler::sample(frame.textures, position);
                    } else return boundary.template carrier<filter>(frame, position);
                }, frames...);
            };
            constexpr float start = direction == TraceDirection::Forward ? 0.f : 1.f;
            return advance<direction>(point, dt, velocity(point, start), velocity, boundary);
        }

        template <TraceDirection direction, Location site, Filter filter, typename Boundary, typename... Frames>
            requires (Boundary::periodic != PeriodicAxes::XYZ)
        __device__ static TraceResult trace_at(int3 index, float dt, const Boundary& boundary, const Frames&... frames) {
            return trace<direction, filter>(Domain::template index_to_grid<site>(index), dt, boundary, frames...);
        }

        template <TraceDirection direction, Filter filter, typename View, typename Write>
            requires detail::TraceVelocity<filter, Domain, View> && detail::TraceMap<Write, Domain>
        static void map(View velocity, Write dst, float dt, cuda::stream_ref stream) {
            detail::trace_map<Trajectory, direction, filter><<<map_blocks<Write>, threads, 0, stream.get()>>>(dst, dt, velocity);
        }

        template <TraceDirection direction, Filter filter, typename Current, typename Next, typename Write>
            requires detail::TraceVelocity<filter, Domain, Current> && detail::TraceVelocity<filter, Domain, Next> && detail::TraceMap<Write, Domain>
        static void map(Current current, Next next, Write dst, float dt, cuda::stream_ref stream) {
            detail::trace_map<Trajectory, direction, filter><<<map_blocks<Write>, threads, 0, stream.get()>>>(dst, dt, current, next);
        }

        template <TraceDirection direction, Filter filter, typename View, typename Write, typename Boundary>
            requires detail::TraceVelocity<filter, Domain, View, Boundary::periodic> && detail::EventMap<Write, Domain, Boundary::periodic, true>
        static void map(View velocity, Write dst, const Boundary& boundary, float dt, cuda::stream_ref stream) {
            detail::trace_map<Trajectory, direction, filter><<<map_blocks<Write>, threads, 0, stream.get()>>>(dst, dt, boundary, velocity);
        }

        template <TraceDirection direction, Filter filter, typename Current, typename Next, typename Write, typename Boundary>
            requires detail::TraceVelocity<filter, Domain, Current, Boundary::periodic> && detail::TraceVelocity<filter, Domain, Next, Boundary::periodic>
                  && detail::EventMap<Write, Domain, Boundary::periodic, true>
        static void map(Current current, Next next, Write dst, const Boundary& boundary, float dt, cuda::stream_ref stream) {
            detail::trace_map<Trajectory, direction, filter><<<map_blocks<Write>, threads, 0, stream.get()>>>(dst, dt, boundary, current, next);
        }

    private:
        static constexpr auto threads = detail::trajectory_threads;
        template <typename Write>
        static constexpr dim3 map_blocks = [] {
            constexpr auto n = [] {
                if constexpr (requires { typename Write::value_type; }) return Write::value_type::Lattice::active_box.extent;
                else return Write::Lattice::active_box.extent;
            }();
            return dim3{(n.x + threads.x - 1) / threads.x, (n.y + threads.y - 1) / threads.y, (n.z + threads.z - 1) / threads.z};
        }();

        template <Filter filter, Location site = Location::Cell, typename Point, typename View, typename... Next>
        __device__ static float3 sample(Point point, float time, const View& current, const Next&... next) {
            const auto read = [&](const auto& frame) {
                using Frame = std::remove_cvref_t<decltype(frame)>;
                if constexpr (requires { frame.textures; }) {
                    if constexpr (std::same_as<Point, int3>) return Frame::Sampler::sample(frame.textures, Domain::template index_to_grid<site>(point));
                    else return Frame::Sampler::sample(frame.textures, point);
                } else if constexpr (std::same_as<Point, int3>) {
                    using Shift = Transfer<filter == Filter::Trilinear ? 2 : 4>;
                    if constexpr (std::is_void_v<typename Frame::Lattice>) {
                        const cuda::std::array<Boundary<float>, 3> periodic{};
                        const cuda::std::array<BoundaryValues<float>, 3> zero{};
                        return Shift::template at<site>(frame, point, periodic, zero);
                    } else return Shift::template at<site>(frame, point, Boundary<float3>{}, BoundaryValues<float3>{});
                } else return Sampler<filter>::sample_periodic(frame, point);
            };
            return interpolate(time, read, current, next...);
        }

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

        template <TraceDirection direction, typename Velocity, typename Boundary = std::nullptr_t>
        __device__ static auto advance(float3 point, float dt, float3 first, const Velocity& velocity, const Boundary& boundary = nullptr) {
            TraceResult result{point, direction == TraceDirection::Forward ? 1.f : 0.f};
            constexpr bool forward = direction == TraceDirection::Forward;
            constexpr auto inv = Domain::inverse_spacing;
            const float h = dt * (forward ? 1.f / segments : -1.f / segments);
            const float3 scale{h * inv.x, h * inv.y, h * inv.z};
            const auto increment = [&](float3 v) { return float3{v.x * scale.x, v.y * scale.y, v.z * scale.z}; };
            const auto shift = [](float3 p, float3 k, float a) { return float3{fmaf(a, k.x, p.x), fmaf(a, k.y, p.y), fmaf(a, k.z, p.z)}; };

            for (int j = 0; j < segments; ++j) {
                const auto time = [&](float c) { return (forward ? j + c : (segments - j) - c) / segments; };
                const auto previous = point;
                const auto k1 = increment(j == 0 ? first : velocity(point, time(0.f)));
                if constexpr (method == TraceMethod::Euler) {
                    point = shift(point, k1, 1.f);
                } else if constexpr (method == TraceMethod::Heun) {
                    const auto k2 = increment(velocity(shift(point, k1, 1.f), time(1.f)));
                    point = shift(point, {k1.x + k2.x, k1.y + k2.y, k1.z + k2.z}, .5f);
                } else {
                    const auto k2 = increment(velocity(shift(point, k1, .5f), time(.5f)));
                    if constexpr (method == TraceMethod::Midpoint) {
                        point = shift(point, k2, 1.f);
                    } else if constexpr (method == TraceMethod::Kutta3) {
                        const float3 stage{2.f * k2.x - k1.x, 2.f * k2.y - k1.y, 2.f * k2.z - k1.z};
                        const auto k3 = increment(velocity(shift(point, stage, 1.f), time(1.f)));
                        point = shift(point, {k1.x + 4.f * k2.x + k3.x, k1.y + 4.f * k2.y + k3.y, k1.z + 4.f * k2.z + k3.z}, 1.f / 6.f);
                    } else if constexpr (method == TraceMethod::RK4) {
                        const auto k3 = increment(velocity(shift(point, k2, .5f), time(.5f)));
                        const auto k4 = increment(velocity(shift(point, k3, 1.f), time(1.f)));
                        point = shift(point, {k1.x + 2.f * (k2.x + k3.x) + k4.x,
                                              k1.y + 2.f * (k2.y + k3.y) + k4.y,
                                              k1.z + 2.f * (k2.z + k3.z) + k4.z}, 1.f / 6.f);
                    }
                }
                if constexpr (!std::is_null_pointer_v<Boundary>) {
                    if (boundary.template intersect<Domain, direction>(previous, point, time(0.f), time(1.f), velocity, result)) return result;
                }
            }
            if constexpr (std::is_null_pointer_v<Boundary>) return point;
            else {
                result.point = point;
                return result;
            }
        }
    };
}
#endif
