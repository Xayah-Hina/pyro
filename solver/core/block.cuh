#ifndef PYRO_SOLVER_CORE_BLOCK_CUH
#define PYRO_SOLVER_CORE_BLOCK_CUH
#include <cuda_runtime.h>

namespace pyro {
    template <unsigned x, unsigned y, unsigned z>
    struct Block3D {
        static constexpr dim3 threads{x, y, z};

        static constexpr dim3 blocks(int3 n) { return {(n.x + x - 1) / x, (n.y + y - 1) / y, (n.z + z - 1) / z}; }

        __device__ static int3 index() { return {int(blockIdx.x * x + threadIdx.x), int(blockIdx.y * y + threadIdx.y), int(blockIdx.z * z + threadIdx.z)}; }

        __device__ static bool contains(int3 index, int3 n) { return (n.x % x == 0 || index.x < n.x) && (n.y % y == 0 || index.y < n.y) && (n.z % z == 0 || index.z < n.z); }
    };
}
#endif
