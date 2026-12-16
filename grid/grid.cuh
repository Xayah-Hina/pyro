#ifndef PYRO_GRID_GRID_CUH
#define PYRO_GRID_GRID_CUH
#include <concepts>
#include <cstddef>
#include <cuda_runtime.h>

namespace pyro {
    enum struct Axis : unsigned char { X, Y, Z };

    enum struct Location : unsigned char { Cell = 0b000, FaceX = 0b001, FaceY = 0b010, FaceZ = 0b100, EdgeX = 0b110, EdgeY = 0b101, EdgeZ = 0b011, Vertex = 0b111 };

    enum struct PeriodicAxes : unsigned char { None = 0b000, X = 0b001, Y = 0b010, Z = 0b100, XY = 0b011, XZ = 0b101, YZ = 0b110, XYZ = 0b111 };

    template <typename T>
    concept IndexCoordinate = std::same_as<T, int3> || std::same_as<T, float3>;

    template <unsigned x, unsigned y, unsigned z>
    struct Block3D {
        static constexpr dim3 threads{x, y, z};

        static constexpr dim3 blocks(int3 n) { return {(n.x + x - 1) / x, (n.y + y - 1) / y, (n.z + z - 1) / z}; }

        __device__ static int3 index() { return {int(blockIdx.x * x + threadIdx.x), int(blockIdx.y * y + threadIdx.y), int(blockIdx.z * z + threadIdx.z)}; }

        __device__ static bool contains(int3 index, int3 n) { return (n.x % x == 0 || index.x < n.x) && (n.y % y == 0 || index.y < n.y) && (n.z % z == 0 || index.z < n.z); }
    };

    struct IndexBox {
        int3 first, extent;

        __host__ __device__ constexpr std::size_t size() const { return static_cast<std::size_t>(extent.x) * extent.y * extent.z; }

        template <IndexCoordinate T>
        __host__ __device__ constexpr T local_index(T index) const {
            return {index.x - first.x, index.y - first.y, index.z - first.z};
        }

        template <IndexCoordinate T>
        __host__ __device__ constexpr T global_index(T local) const {
            return {local.x + first.x, local.y + first.y, local.z + first.z};
        }

        __host__ __device__ constexpr IndexBox expanded(int3 lower, int3 upper) const { return {{first.x - lower.x, first.y - lower.y, first.z - lower.z}, {extent.x + lower.x + upper.x, extent.y + lower.y + upper.y, extent.z + lower.z + upper.z}}; }
    };

    template <typename Preset>
    struct Grid {
        static constexpr int3 resolution   = Preset::resolution;
        static constexpr float3 origin     = Preset::origin;
        static constexpr float3 spacing    = Preset::spacing;
        static constexpr bool isotropic    = spacing.x == spacing.y && spacing.y == spacing.z;
        static constexpr float cell_volume = spacing.x * spacing.y * spacing.z;
        static constexpr float3 inverse_spacing{1.f / spacing.x, 1.f / spacing.y, 1.f / spacing.z};
        static constexpr float3 physical_extent{resolution.x * spacing.x, resolution.y * spacing.y, resolution.z * spacing.z};
        static constexpr float3 face_areas{spacing.y * spacing.z, spacing.z * spacing.x, spacing.x * spacing.y};

        template <Location site>
        static constexpr int location_bits = static_cast<int>(site);

        template <Location site>
        static constexpr float3 offset{(location_bits<site> & 1) ? 0.f : .5f, (location_bits<site> & 2) ? 0.f : .5f, (location_bits<site> & 4) ? 0.f : .5f};

        template <Location site>
        __host__ __device__ static constexpr int3 extent(PeriodicAxes periodic) {
            const int bits = location_bits<site> & ~static_cast<int>(periodic);
            return {resolution.x + (bits & 1), resolution.y + ((bits >> 1) & 1), resolution.z + ((bits >> 2) & 1)};
        }

        template <Location site>
        __host__ __device__ static constexpr IndexBox index_box(PeriodicAxes periodic) {
            return {{}, extent<site>(periodic)};
        }

        __host__ __device__ static constexpr float3 world_to_grid(float3 position) {
            constexpr auto o   = origin;
            constexpr auto inv = inverse_spacing;
            return {(position.x - o.x) * inv.x, (position.y - o.y) * inv.y, (position.z - o.z) * inv.z};
        }

        __host__ __device__ static constexpr float3 grid_to_world(float3 point) {
            constexpr auto o = origin;
            constexpr auto h = spacing;
            return {o.x + point.x * h.x, o.y + point.y * h.y, o.z + point.z * h.z};
        }

        template <Location site, IndexCoordinate T>
        __host__ __device__ static constexpr float3 index_to_grid(T index) {
            constexpr auto shift = offset<site>;
            return {index.x + shift.x, index.y + shift.y, index.z + shift.z};
        }

        template <Location site>
        __host__ __device__ static constexpr float3 grid_to_index(float3 point) {
            constexpr auto shift = offset<site>;
            return {point.x - shift.x, point.y - shift.y, point.z - shift.z};
        }

        template <Location site, IndexCoordinate T>
        __host__ __device__ static constexpr float3 index_to_world(T index) {
            return grid_to_world(index_to_grid<site>(index));
        }

        template <Location site>
        __host__ __device__ static constexpr float3 world_to_index(float3 position) {
            return grid_to_index<site>(world_to_grid(position));
        }
    };
}
#endif
