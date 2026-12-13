#ifndef PYRO_NUMERICS_MEAN_CUH
#define PYRO_NUMERICS_MEAN_CUH
#include "../core/reduction.cuh"
#include "../grid/field.cuh"
#include <concepts>
#include <cuda/buffer>
#include <cuda/memory_pool>

namespace pyro {
    namespace detail {
        template <typename View, typename Domain, bool writable = false>
        concept MeanCell = std::same_as<View, typename View::FieldType::template View<writable>>
                        && std::same_as<typename View::FieldType::Domain, Domain>
                        && std::same_as<typename View::FieldType::Value, float>
                        && (View::FieldType::location == Location::Cell);

        template <typename Mean, typename Write, typename T, typename Guard>
        __global__ void subtract_cell_mean(Write field, const T* mean, Guard enabled) {
            if constexpr (!std::is_null_pointer_v<Guard>) if (!*enabled) return;
            const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= Mean::count) return;
            const int3 index = Mean::index(i);
            field.store(index, static_cast<float>(T(field.load(index)) - *mean));
        }
    }

    template <typename GridType, typename T = double, int threads = 256, unsigned block_limit = 4096>
        requires (std::same_as<T, double> || std::same_as<T, float>)
    struct CellMean {
        using Domain = GridType;
        static constexpr unsigned count = Domain::template index_box<Location::Cell>().size();
        using Reduce = TransformReduce<count, threads, block_limit>;
        static constexpr std::size_t scratch_bytes = Reduce::template byte_count<T>;

        cuda::stream_ref stream;
        cuda::buffer<std::byte, cuda::mr::device_accessible> scratch;

        CellMean(cuda::stream_ref stream, cuda::device_memory_pool& pool)
            : stream(stream), scratch(stream, pool.as_ref()) {
            if constexpr (scratch_bytes > 0) scratch = cuda::make_buffer<std::byte>(stream, pool.as_ref(), scratch_bytes, cuda::no_init);
        }

        __device__ static int3 index(unsigned i) {
            constexpr auto n = Domain::resolution;
            const unsigned row = i / n.x;
            return {static_cast<int>(i % n.x), static_cast<int>(row % n.y), static_cast<int>(row / n.y)};
        }

        template <typename Read>
        struct Sum {
            using Partial = T;
            Read field;

            __device__ void accumulate(T& sum, unsigned i) const { sum += T(field.load(index(i))); }
            __device__ void finish(T sum, T& output) const { output = sum / T(count); }
        };

        template <detail::MeanCell<Domain> Read, typename Guard = std::nullptr_t>
        static void compute(Read field, T* output, std::byte* workspace, cuda::stream_ref stream, Guard enabled = nullptr) {
            Reduce::apply(Sum<Read>{field}, output, workspace, stream, enabled);
        }

        template <detail::MeanCell<Domain, true> Write, typename Guard = std::nullptr_t>
        static void remove(Write field, T* output, std::byte* workspace, cuda::stream_ref stream, Guard enabled = nullptr) {
            Reduce::apply(Sum<Write>{field}, output, workspace, stream, enabled);
            detail::subtract_cell_mean<CellMean><<<(count + threads - 1) / threads, threads, 0, stream.get()>>>(field, output, enabled);
        }

        template <detail::MeanCell<Domain> Read>
        void compute(Read field, T* output) {
            compute(field, output, scratch.data(), stream);
        }

        template <typename Field>
            requires detail::MeanCell<typename Field::ReadView, Domain> && detail::MeanCell<typename Field::WriteView, Domain, true>
        void remove(Field& field, T* output) {
            remove(field.write_view(), output, scratch.data(), stream);
        }
    };
}
#endif
