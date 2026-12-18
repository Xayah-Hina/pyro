#ifndef PYRO_SOLVER_CORE_BLOCK_CUH
#define PYRO_SOLVER_CORE_BLOCK_CUH
#include <cuda/cmath>
#include <cuda/launch>
#include <cuda_runtime.h>

namespace pyro {
    struct Block3D {
        static constexpr auto block   = cuda::block_dims<32, 4, 2>();
        static constexpr auto threads = cuda::gpu_thread.dims(cuda::block, cuda::make_hierarchy(block));
        using Config                  = decltype(cuda::make_config(cuda::grid_dims(dim3{}), block));

        static constexpr Config config(int3 n) {
            const dim3 grid{cuda::ceil_div(n.x, threads.x), cuda::ceil_div(n.y, threads.y), cuda::ceil_div(n.z, threads.z)};
            return cuda::make_config(cuda::grid_dims(grid), block);
        }

        __device__ static bool contains(int3 index, int3 n) {
            constexpr auto b = threads;
            return (n.x % b.x == 0 || index.x < n.x) && (n.y % b.y == 0 || index.y < n.y) && (n.z % b.z == 0 || index.z < n.z);
        }
    };
}
#endif
