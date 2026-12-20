#ifndef PYRO_SOLVER_FLUID_SOURCE_CUH
#define PYRO_SOLVER_FLUID_SOURCE_CUH
#include "solver/core/block.cuh"
#include "solver/grid/boundary.cuh"
#include "solver/grid/field.cuh"
#include "solver/grid/grid.cuh"
#include "solver/grid/types.cuh"
#include "solver/numerics/transfer.cuh"
#include <algorithm>
#include <cmath>
#include <concepts>
#include <cuda/launch>
#include <cuda/stream>
#include <numbers>
#include <type_traits>

namespace pyro {
    enum struct Falloff : unsigned char { Hard, Linear, Smoothstep };
    enum struct ScalarSourceMode : unsigned char { Add, Replace, Maximum, Minimum, Relax, Multiply };
    enum struct VelocitySourceMode : unsigned char { Acceleration, Target, Set };

    struct SourceBounds {
        float3 center, half_extent;

        template <typename Lattice>
        IndexBox region() const {
            constexpr auto n   = Lattice::active_box.extent;
            const auto p       = Lattice::Domain::template world_to_index<Lattice::location>(center);
            constexpr auto inv = Lattice::Domain::inverse_spacing;
            const float3 r{half_extent.x * inv.x, half_extent.y * inv.y, half_extent.z * inv.z};
            const int3 begin{std::max(0, int(std::floor(p.x - r.x))), std::max(0, int(std::floor(p.y - r.y))), std::max(0, int(std::floor(p.z - r.z)))};
            const int3 end{std::min(n.x, int(std::ceil(p.x + r.x)) + 1), std::min(n.y, int(std::ceil(p.y + r.y)) + 1), std::min(n.z, int(std::ceil(p.z + r.z)) + 1)};
            return {begin, {end.x - begin.x, end.y - begin.y, end.z - begin.z}};
        }

        template <Falloff profile>
        __device__ static float weight(float depth, float width) {
            if constexpr (profile == Falloff::Hard) return float(depth >= 0.f);
            const float t = __saturatef(depth / width);
            if constexpr (profile == Falloff::Linear) return t;
            return t * t * (3.f - 2.f * t);
        }
    };

    template <Falloff profile>
    struct Sphere {
        float3 center;
        float radius, width{};

        SourceBounds bounds() const { return {center, {radius, radius, radius}}; }

        __device__ float operator()(float3 point) const {
            const float x = point.x - center.x, y = point.y - center.y, z = point.z - center.z;
            if constexpr (profile == Falloff::Hard) return float(x * x + y * y + z * z <= radius * radius);
            return SourceBounds::weight<profile>(radius - sqrtf(x * x + y * y + z * z), width);
        }
    };

    template <Falloff profile>
    struct Box {
        float3 center, half_extent;
        float width{};

        SourceBounds bounds() const { return {center, half_extent}; }

        __device__ float operator()(float3 point) const {
            const float x = half_extent.x - fabsf(point.x - center.x);
            const float y = half_extent.y - fabsf(point.y - center.y);
            const float z = half_extent.z - fabsf(point.z - center.z);
            return SourceBounds::weight<profile>(fminf(x, fminf(y, z)), width);
        }
    };

    template <Falloff profile, Axis axis>
    struct Cylinder {
        float3 center;
        float radius, half_height, width{};

        SourceBounds bounds() const { return {center, {axis == Axis::X ? half_height : radius, axis == Axis::Y ? half_height : radius, axis == Axis::Z ? half_height : radius}}; }

        __device__ float operator()(float3 point) const {
            const float x = point.x - center.x, y = point.y - center.y, z = point.z - center.z;
            const float radial = axis == Axis::X ? y * y + z * z : axis == Axis::Y ? x * x + z * z : x * x + y * y;
            const float cap    = half_height - fabsf(axis == Axis::X ? x : axis == Axis::Y ? y : z);
            if constexpr (profile == Falloff::Hard) return float(cap >= 0.f && radial <= radius * radius);
            return SourceBounds::weight<profile>(fminf(cap, radius - sqrtf(radial)), width);
        }
    };

    namespace detail {
        __device__ inline bool source_index(const Block3D::Config& config, IndexBox box, int3& index) {
            const int3 p = cuda::gpu_thread.index_as<int>(cuda::grid, config);
            if (!Block3D::contains(p, box.extent)) return false;
            index = box.global_index(p);
            return true;
        }

        template <typename Lattice, typename... Terms>
        IndexBox source_region(const Terms&... terms) {
            if constexpr (sizeof...(Terms) != 1) return Lattice::active_box;
            else {
                const auto& term = (terms, ...);
                if constexpr (requires { term.mask.bounds(); }) return term.mask.bounds().template region<Lattice>();
                else if constexpr (requires { term.drive.mask.bounds(); }) return term.drive.mask.bounds().template region<Lattice>();
                else return Lattice::active_box;
            }
        }

        template <typename Lattice, typename Input>
        __device__ float source_value(const Input& input, int3 index) {
            if constexpr (std::same_as<Input, float>) return input;
            else if constexpr (requires { typename Input::FieldType; }) {
                static_assert(std::same_as<typename Lattice::Domain, typename Input::FieldType::Domain>);
                if constexpr (Input::Lattice::location == Lattice::location) return input.load(index);
                else {
                    Boundary<float> boundary{};
                    constexpr auto clamp = Extension::Clamp;
                    boundary.extension   = {clamp, clamp, clamp, clamp, clamp, clamp};
                    return Transfer<2>::template at<Lattice::location>(input, index, boundary, BoundaryValues<float>{});
                }
            } else return input(Lattice::Domain::template index_to_world<Lattice::location>(index));
        }

        template <typename Write, typename... Terms>
        __global__ void update_scalar(Block3D::Config config, Write field, IndexBox region, float dt, Terms... terms) {
            int3 index;
            if (!source_index(config, region, index)) return;
            float value       = field.load(index);
            const auto update = [&](const auto& term) {
                if constexpr (std::same_as<std::remove_cvref_t<decltype(term)>, float>) value *= term;
                else value = term.template apply<typename Write::Lattice>(index, value, dt);
            };
            (update(terms), ...);
            field.store(index, value);
        }
    }

    template <ScalarSourceMode mode, typename Input, typename Mask>
    struct ScalarSource {
        Input value;
        Mask mask  = 1.f;
        float rate = 1.f;

        template <typename Lattice>
        __device__ float derivative(int3 index, float q) const
            requires (mode == ScalarSourceMode::Add || mode == ScalarSourceMode::Relax || mode == ScalarSourceMode::Multiply)
        {
            const float w = detail::source_value<Lattice>(mask, index);
            const float s = detail::source_value<Lattice>(value, index);
            if constexpr (mode == ScalarSourceMode::Add) return w * s;
            if constexpr (mode == ScalarSourceMode::Relax) return rate * w * (s - q);
            else return w * s * q;
        }

        template <typename Lattice>
        __device__ float apply(int3 index, float q, float dt) const {
            const float w = detail::source_value<Lattice>(mask, index);
            if (w == 0.f) return q;
            const float s = detail::source_value<Lattice>(value, index);
            if constexpr (mode == ScalarSourceMode::Add) return fmaf(dt * w, s, q);
            if constexpr (mode == ScalarSourceMode::Replace) return w == 1.f ? s : fmaf(w, s - q, q);
            if constexpr (mode == ScalarSourceMode::Maximum) return fmaf(w, fmaxf(q, s) - q, q);
            if constexpr (mode == ScalarSourceMode::Minimum) return fmaf(w, fminf(q, s) - q, q);
            if constexpr (mode == ScalarSourceMode::Relax) return fmaf(-expm1f(-rate * w * dt), s - q, q);
            if constexpr (mode == ScalarSourceMode::Multiply) return q * expf(w * s * dt);
        }
    };

    template <VelocitySourceMode mode, typename Input, typename Mask>
    struct VelocitySource {
        Input value;
        Mask mask  = 1.f;
        float rate = 1.f;

        template <Axis axis>
        static constexpr bool acts_on = true;

        template <typename Read>
        struct Rate {
            VelocitySource drive;
            Read previous;

            template <Axis axis>
            static constexpr bool acts_on = true;

            template <typename Lattice, Axis axis>
            __device__ float apply(int3 index, float u, float dt) const {
                const float old = [&] {
                    if constexpr (!Read::FieldType::is_packed) return FieldAxis<Lattice, axis>::component(previous).load(index);
                    else {
                        const auto v = previous.load(index);
                        return FieldAxis<Lattice, axis>::component(v);
                    }
                }();
                const float w = detail::source_value<Lattice>(drive.mask, index);
                if (w == 0.f) return u;
                return fmaf(dt * drive.rate * w, drive.template target<Lattice, axis>(index) - old, u);
            }
        };

        template <typename Read>
        auto derivative(Read v) const
            requires (mode == VelocitySourceMode::Target)
        {
            return Rate<Read>{*this, v};
        }

        template <typename Lattice, Axis axis>
        __device__ float apply(int3 index, float u, float dt) const {
            const float w = detail::source_value<Lattice>(mask, index);
            if (w == 0.f) return u;
            const float desired = target<Lattice, axis>(index);
            if constexpr (mode == VelocitySourceMode::Acceleration) return fmaf(dt * w, desired, u);
            if constexpr (mode == VelocitySourceMode::Target) return fmaf(-expm1f(-rate * w * dt), desired - u, u);
            if constexpr (mode == VelocitySourceMode::Set) return w == 1.f ? desired : fmaf(w, desired - u, u);
        }

    private:
        template <typename Lattice, Axis axis>
        __device__ float target(int3 index) const {
            if constexpr (std::same_as<std::remove_cv_t<Input>, float3>) return FieldAxis<Lattice, axis>::component(value);
            else if constexpr (requires { typename Input::FieldType; }) {
                static_assert(std::same_as<typename Lattice::Domain, typename Input::FieldType::Domain>);
                if constexpr (!Input::FieldType::is_packed) return detail::source_value<Lattice>(FieldAxis<Lattice, axis>::component(value), index);
                else {
                    Boundary<float3> boundary{};
                    constexpr auto clamp = Extension::Clamp;
                    boundary.extension   = {clamp, clamp, clamp, clamp, clamp, clamp};
                    return Transfer<2>::template component<axis, Lattice::location>(value, index, boundary, BoundaryValues<float3>{});
                }
            } else {
                const auto v = value(Lattice::Domain::template index_to_world<Lattice::location>(index));
                return FieldAxis<Lattice, axis>::component(v);
            }
        }
    };

    struct Dissipation {
        float rate;

        static constexpr Dissipation half_life(float seconds) { return {std::numbers::ln2_v<float> / seconds}; }

        template <typename Lattice>
        __device__ float derivative(int3, float q) const {
            return -rate * q;
        }

        float factor(float dt) const { return std::exp(-rate * dt); }
    };

    struct ContinuousSource {
        template <typename Read, typename Write, typename... Terms>
        __device__ static void run(int3 p, Read src, Write dst, float dt, float stage_time, Terms... terms) {
            const float q       = src.load(p);
            const auto evaluate = [&](const auto& term) {
                if constexpr (requires { term.spatial_rate(src, p, stage_time); }) return term.spatial_rate(src, p, stage_time);
                else return term.template derivative<typename Read::Lattice>(p, q);
            };
            const float rate = (evaluate(terms) + ...);
            dst.store(p, fmaf(dt, rate, dst.load(p)));
        }
    };

    struct ScalarUpdate {
        template <typename Write, typename... Terms>
            requires (sizeof...(Terms) > 0 && Write::Lattice::location == Location::Cell && std::same_as<typename Write::FieldType::Value, float>)
        static void apply(Write field, float dt, cuda::stream_ref stream, const Terms&... terms) {
            const auto box = detail::source_region<typename Write::Lattice>(terms...);
            const auto n   = box.extent;
            if (n.x <= 0 || n.y <= 0 || n.z <= 0) return;
            const auto prepare = [dt](const auto& term) {
                if constexpr (requires { term.factor(dt); }) return term.factor(dt);
                else return term;
            };
            cuda::launch(stream, Block3D::config(n), detail::update_scalar<Write, decltype(prepare(terms))...>, field, box, dt, prepare(terms)...);
        }
    };
}
#endif
