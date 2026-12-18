#ifndef PYRO_SOLVER_FLUID_SOURCE_REGION_CUH
#define PYRO_SOLVER_FLUID_SOURCE_REGION_CUH
#include "solver/core/block.cuh"
#include "solver/grid/boundary.cuh"
#include "solver/numerics/transfer.cuh"
#include "types.cuh"
#include <algorithm>
#include <cmath>
#include <concepts>

namespace pyro {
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
    }
}
#endif
