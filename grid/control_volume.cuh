#ifndef PYRO_GRID_CONTROL_VOLUME_CUH
#define PYRO_GRID_CONTROL_VOLUME_CUH
#include "field.cuh"
#include <cstddef>
#include <cuda/stream>

namespace pyro {
    namespace detail {
        template <typename Volume, typename Operation, typename... Args>
        __global__ void sweep(Args... args) {
            const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
            if constexpr (Volume::count % 256 != 0)
                if (i >= Volume::count) return;
            Operation::run(Volume::index(i), args...);
        }
    }

    template <typename Lattice>
    struct ControlVolume {
        static constexpr auto site         = Lattice::location;
        static constexpr auto axes         = Lattice::periodic;
        static constexpr auto n            = Lattice::active_box.extent;
        static constexpr unsigned count    = Lattice::active_box.size();
        static constexpr std::size_t bytes = (count * sizeof(float) + 15) / 16 * 16;
        using Scalar                       = Field<typename Lattice::Domain, FP32, site, Storage::Linear, axes, NoGhost>;

        __host__ __device__ static constexpr int3 index(unsigned i) {
            constexpr auto shape = n;
            const unsigned row   = i / shape.x;
            return {int(i % shape.x), int(row % shape.y), int(row / shape.y)};
        }

        template <Axis axis>
        __device__ static int3 shift(int3 p, int offset) {
            using Geometry = FieldAxis<Lattice, axis>;
            int& i         = Geometry::component(p);
            i += offset;
            if constexpr (Geometry::periodic && Geometry::count == 1) i = 0;
            else if constexpr (Geometry::periodic) i = i < 0 ? i + Geometry::count : i >= Geometry::count ? i - Geometry::count : i;
            return p;
        }

        template <Axis axis>
        __device__ static float fraction(int3 p) {
            using Geometry = FieldAxis<Lattice, axis>;
            if constexpr (Geometry::on_grid && !Geometry::periodic)
                if (Geometry::component(p) == 0 || Geometry::component(p) == Geometry::length) return .5f;
            return 1.f;
        }

        __device__ static float weight(int3 p) { return fraction<Axis::X>(p) * fraction<Axis::Y>(p) * fraction<Axis::Z>(p); }

        template <typename Operation, typename... Args>
        static void launch(cuda::stream_ref stream, Args... args) {
            detail::sweep<ControlVolume, Operation><<<(count + 255) / 256, 256, 0, stream.get()>>>(args...);
        }
    };
}
#endif
