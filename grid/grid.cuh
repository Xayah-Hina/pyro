#ifndef PYRO_GRID_GRID_CUH
#define PYRO_GRID_GRID_CUH
#include <vector_types.h>
namespace pyro {
    enum struct Location { Cell, Vertex, FaceX, FaceY, FaceZ, EdgeX, EdgeY, EdgeZ };
    template <Location site>
    struct LocationTraits {
        static constexpr int3 extent_increment = []() consteval -> int3 {
            switch (site) {
            case Location::Cell: return {0, 0, 0};
            case Location::Vertex: return {1, 1, 1};
            case Location::FaceX: return {1, 0, 0};
            case Location::FaceY: return {0, 1, 0};
            case Location::FaceZ: return {0, 0, 1};
            case Location::EdgeX: return {0, 1, 1};
            case Location::EdgeY: return {1, 0, 1};
            case Location::EdgeZ: return {1, 1, 0};
            }
            throw "Unknown grid location";
        }();
        static constexpr float3 offset{extent_increment.x ? 0.f : .5f, extent_increment.y ? 0.f : .5f, extent_increment.z ? 0.f : .5f};
    };
    struct Grid {
        int3 resolution;
        float3 origin;
        float3 spacing;
        template <Location site>
        __host__ __device__ constexpr int3 extent() const {
            constexpr auto increment = LocationTraits<site>::extent_increment;
            return {resolution.x + increment.x, resolution.y + increment.y, resolution.z + increment.z};
        }
        template <Location site>
        __host__ __device__ constexpr float3 index_to_world(int3 index) const {
            constexpr auto offset = LocationTraits<site>::offset;
            return {origin.x + (index.x + offset.x) * spacing.x, origin.y + (index.y + offset.y) * spacing.y, origin.z + (index.z + offset.z) * spacing.z};
        }
        template <Location site>
        __host__ __device__ constexpr float3 world_to_index(float3 position) const {
            constexpr auto offset = LocationTraits<site>::offset;
            return {(position.x - origin.x) / spacing.x - offset.x, (position.y - origin.y) / spacing.y - offset.y, (position.z - origin.z) / spacing.z - offset.z};
        }
    };
}
#endif
