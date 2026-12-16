#ifndef PYRO_FLUID_SOURCE_CUH
#define PYRO_FLUID_SOURCE_CUH
#include "../grid/boundary.cuh"
#include "../numerics/transfer.cuh"
#include <algorithm>
#include <cmath>
#include <concepts>
#include <cuda/stream>
#include <type_traits>

namespace pyro {
    enum struct Falloff : unsigned char { Hard, Linear, Smoothstep };
    enum struct SourceMode : unsigned char { Add, Replace, Maximum, Minimum, Relax, Multiply };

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
        __device__ inline bool source_index(IndexBox box, int3& index) {
            const auto p = Block3D<32, 4, 2>::index();
            if (!Block3D<32, 4, 2>::contains(p, box.extent)) return false;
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

        template <typename Lattice, int order, typename Input>
        __device__ float source_value(const Input& input, int3 index) {
            if constexpr (std::same_as<Input, float>) return input;
            else if constexpr (requires { typename Input::FieldType; }) {
                static_assert(std::same_as<typename Lattice::Domain, typename Input::FieldType::Domain> && Input::FieldType::periodic == Lattice::periodic);
                static_assert(order == 2 || Lattice::periodic == PeriodicAxes::XYZ);
                if constexpr (Input::Lattice::location == Lattice::location) return input.load(index);
                else {
                    Boundary<float> boundary{};
                    constexpr auto clamp = Extension::Clamp;
                    boundary.extension   = {clamp, clamp, clamp, clamp, clamp, clamp};
                    return Transfer<order>::template at<Lattice::location>(input, index, boundary, BoundaryValues<float>{});
                }
            } else return input(Lattice::Domain::template index_to_world<Lattice::location>(index));
        }

        template <typename Write, typename... Terms>
        __global__ void update_scalar(Write field, IndexBox region, float dt, Terms... terms) {
            int3 index;
            if (!source_index(region, index)) return;
            float value       = field.load(index);
            const auto update = [&](const auto& term) {
                if constexpr (std::same_as<std::remove_cvref_t<decltype(term)>, float>) value *= term;
                else value = term.template apply<typename Write::Lattice>(index, value, dt);
            };
            (update(terms), ...);
            field.store(index, value);
        }
    }

    template <SourceMode mode, typename Mask, typename Input>
    struct ScalarSource {
        Mask mask;
        Input value;
        float rate = 1.f;

        template <typename Lattice>
        __device__ float derivative(int3 index, float q) const
            requires (mode == SourceMode::Add || mode == SourceMode::Relax || mode == SourceMode::Multiply)
        {
            const float w = detail::source_value<Lattice, 2>(mask, index);
            const float s = detail::source_value<Lattice, 2>(value, index);
            if constexpr (mode == SourceMode::Add) return w * s;
            if constexpr (mode == SourceMode::Relax) return rate * w * (s - q);
            else return w * s * q;
        }

        template <typename Lattice>
        __device__ float apply(int3 index, float q, float dt) const {
            const float w = detail::source_value<Lattice, 2>(mask, index);
            if (w == 0.f) return q;
            const float s = detail::source_value<Lattice, 2>(value, index);
            if constexpr (mode == SourceMode::Add) return fmaf(dt * w, s, q);
            if constexpr (mode == SourceMode::Replace) return w == 1.f ? s : fmaf(w, s - q, q);
            if constexpr (mode == SourceMode::Maximum) return fmaf(w, fmaxf(q, s) - q, q);
            if constexpr (mode == SourceMode::Minimum) return fmaf(w, fminf(q, s) - q, q);
            if constexpr (mode == SourceMode::Relax) return fmaf(-expm1f(-rate * w * dt), s - q, q);
            if constexpr (mode == SourceMode::Multiply) return q * expf(w * s * dt);
        }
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
            constexpr auto b   = Block3D<32, 4, 2>::threads;
            const auto blocks  = Block3D<32, 4, 2>::blocks(n);
            const auto prepare = [dt](const auto& term) {
                if constexpr (requires { term.factor(dt); }) return term.factor(dt);
                else return term;
            };
            detail::update_scalar<<<blocks, b, 0, stream.get()>>>(field, box, dt, prepare(terms)...);
        }
    };
}
#endif
