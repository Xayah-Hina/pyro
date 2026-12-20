#ifndef PYRO_SOLVER_GRID_CONTROL_VOLUME_CUH
#define PYRO_SOLVER_GRID_CONTROL_VOLUME_CUH
#include "field.cuh"
#include "grid.cuh"
#include "solver/core/memory.cuh"
#include "types.cuh"
#include <cstddef>
#include <cuda/cmath>
#include <cuda/launch>
#include <cuda/stream>

namespace pyro {
    namespace detail {
        template <typename Volume, typename Operation, typename... Args>
        __global__ void sweep(Args... args) {
            const unsigned i = cuda::gpu_thread.index(cuda::grid).x;
            if constexpr (Volume::count % 256 != 0)
                if (i >= Volume::count) return;
            Operation::run(Volume::index(i), args...);
        }
    }

    template <typename Lattice>
    struct ControlVolume {
        static constexpr auto site         = Lattice::location;
        static constexpr auto n            = Lattice::active_box.extent;
        static constexpr unsigned count    = Lattice::active_box.size();
        static constexpr std::size_t bytes = cuda::round_up(count * sizeof(float), 16);
        using Scalar                       = Field<typename Lattice::Domain, FP32, site, Storage::Linear, NoGhost>;

        __host__ __device__ static constexpr int3 index(unsigned i) {
            constexpr auto shape = n;
            const unsigned row   = i / shape.x;
            return {int(i % shape.x), int(row % shape.y), int(row / shape.y)};
        }

        template <Axis axis>
        __device__ static int3 shift(int3 p, int offset) {
            FieldAxis<Lattice, axis>::component(p) += offset;
            return p;
        }

        template <Axis axis>
        __device__ static float fraction(int3 p) {
            using Geometry = FieldAxis<Lattice, axis>;
            if constexpr (Geometry::on_grid)
                if (Geometry::component(p) == 0 || Geometry::component(p) == Geometry::length) return .5f;
            return 1.f;
        }

        __device__ static float weight(int3 p) { return fraction<Axis::X>(p) * fraction<Axis::Y>(p) * fraction<Axis::Z>(p); }

        template <typename Operation, typename... Args>
        static void launch(cuda::stream_ref stream, Args... args) {
            cuda::launch(stream, cuda::distribute<256>(count), detail::sweep<ControlVolume, Operation, Args...>, args...);
        }
    };
}
#endif
