#ifndef PYRO_SOLVER_CORE_REDUCTION_CUH
#define PYRO_SOLVER_CORE_REDUCTION_CUH
#include <cstddef>
#include <cub/block/block_reduce.cuh>
#include <cuda/cmath>
#include <cuda/launch>
#include <cuda/stream>
#include <cuda_runtime.h>
#include <type_traits>

namespace pyro {
    namespace detail {
        template <unsigned count, int threads, unsigned blocks, bool final, bool guarded, typename Operation, typename Result, typename Guard>
        __global__ void reduce_values(Operation op, typename Operation::Partial* partials, Result* output, Guard enabled) {
            if constexpr (!std::is_null_pointer_v<Guard>)
                if (!*enabled) return;
            if constexpr (guarded)
                if (!output->active()) return;
            using Block = cub::BlockReduce<typename Operation::Partial, threads, cub::BLOCK_REDUCE_WARP_REDUCTIONS>;
            __shared__ typename Block::TempStorage storage;
            const unsigned thread = cuda::gpu_thread.index(cuda::block).x;
            const unsigned block  = cuda::block.index(cuda::grid).x;
            typename Operation::Partial local{};
            if constexpr (final) {
                for (unsigned i = thread; i < blocks; i += threads) local += partials[i];
            } else {
                for (unsigned i = block * threads + thread; i < count; i += blocks * threads) op.accumulate(local, i);
            }
            const auto total = Block(storage).Reduce(local, [](typename Operation::Partial a, const typename Operation::Partial& b) {
                a += b;
                return a;
            });
            if (thread == 0) {
                if constexpr (final || blocks == 1) op.finish(total, *output);
                else partials[block] = total;
            }
        }
    }

    template <unsigned count, int threads, unsigned block_limit>
        requires (count > 0 && threads > 0 && threads <= 1024 && block_limit > 0)
    struct TransformReduce {
        static constexpr unsigned tiles  = cuda::ceil_div(count, threads);
        static constexpr unsigned blocks = tiles < block_limit ? tiles : block_limit;

        template <typename Partial>
        static constexpr std::size_t byte_count = blocks == 1 ? 0 : blocks * sizeof(Partial);

        template <bool guarded, typename Operation, typename Result, typename Guard>
        static void apply(Operation op, Result* output, std::byte* scratch, cuda::stream_ref stream, Guard enabled) {
            auto partials         = reinterpret_cast<typename Operation::Partial*>(scratch);
            constexpr auto config = cuda::make_config(cuda::grid_dims<blocks>(), cuda::block_dims<threads>());
            cuda::launch(stream, config, detail::reduce_values<count, threads, blocks, false, guarded, Operation, Result, Guard>, op, partials, output, enabled);
            if constexpr (blocks > 1) {
                constexpr auto finish = cuda::make_config(cuda::grid_dims<1>(), cuda::block_dims<threads>());
                cuda::launch(stream, finish, detail::reduce_values<count, threads, blocks, true, guarded, Operation, Result, Guard>, op, partials, output, enabled);
            }
        }
    };
}
#endif
