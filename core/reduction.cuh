#ifndef PYRO_CORE_REDUCTION_CUH
#define PYRO_CORE_REDUCTION_CUH
#include <cstddef>
#include <cub/block/block_reduce.cuh>
#include <cuda/stream>
#include <cuda_runtime.h>
#include <type_traits>

namespace pyro {
    namespace detail {
        template <unsigned count, int threads, unsigned blocks, bool final, bool guarded, typename Operation, typename Result, typename Guard>
        __global__ void reduce_values(Operation op, typename Operation::Partial* partials, Result* output, Guard enabled) {
            if constexpr (!std::is_null_pointer_v<Guard>) if (!*enabled) return;
            if constexpr (guarded) if (!output->active()) return;
            using Partial = typename Operation::Partial;
            using Block = cub::BlockReduce<Partial, threads, cub::BLOCK_REDUCE_WARP_REDUCTIONS>;
            __shared__ typename Block::TempStorage storage;
            Partial local{};
            if constexpr (final) {
                for (unsigned i = threadIdx.x; i < blocks; i += threads) local += partials[i];
            } else {
                for (unsigned i = blockIdx.x * threads + threadIdx.x; i < count; i += blocks * threads) op.accumulate(local, i);
            }
            const auto total = Block(storage).Reduce(local, [](Partial a, const Partial& b) {
                a += b;
                return a;
            });
            if (threadIdx.x == 0) {
                if constexpr (final || blocks == 1) op.finish(total, *output);
                else partials[blockIdx.x] = total;
            }
        }
    }

    template <unsigned count, int threads = 256, unsigned block_limit = 4096>
        requires (count > 0 && threads > 0 && threads <= 1024 && block_limit > 0)
    struct TransformReduce {
        static constexpr unsigned tiles = (count - 1) / threads + 1;
        static constexpr unsigned blocks = tiles < block_limit ? tiles : block_limit;

        template <typename Partial>
        static constexpr std::size_t byte_count = blocks == 1 ? 0 : blocks * sizeof(Partial);

        template <bool guarded = false, typename Operation, typename Result, typename Guard = std::nullptr_t>
        static void apply(Operation op, Result* output, std::byte* scratch, cuda::stream_ref stream, Guard enabled = nullptr) {
            auto partials = reinterpret_cast<typename Operation::Partial*>(scratch);
            detail::reduce_values<count, threads, blocks, false, guarded><<<blocks, threads, 0, stream.get()>>>(op, partials, output, enabled);
            if constexpr (blocks > 1) detail::reduce_values<count, threads, blocks, true, guarded><<<1, threads, 0, stream.get()>>>(op, partials, output, enabled);
        }
    };
}
#endif
