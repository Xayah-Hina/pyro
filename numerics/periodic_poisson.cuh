#ifndef PYRO_NUMERICS_PERIODIC_POISSON_CUH
#define PYRO_NUMERICS_PERIODIC_POISSON_CUH
#include "../core/fft.cuh"
#include "poisson.cuh"
#include <concepts>
#include <cuda/buffer>
#include <cuda/memory_pool>
#include <cuda_runtime.h>

namespace pyro {
    namespace detail {
        template <typename View, typename Domain>
        concept PeriodicScalarView = std::same_as<typename View::FieldType::Domain, Domain>
                                  && std::same_as<typename View::FieldType::Format, FP32>
                                  && std::same_as<typename View::FieldType::GhostLayers, Ghost<>>
                                  && (View::FieldType::periodic == PeriodicAxes::XYZ)
                                  && (View::FieldType::layout != Storage::Array)
                                  && (View::FieldType::Memory::stride_x == 1)
                                  && (View::FieldType::Memory::stride_y == Domain::resolution.x)
                                  && (View::FieldType::Memory::stride_z == Domain::resolution.x * Domain::resolution.y);

        template <typename Domain>
        __global__ void poisson_eigenvalues(float* table) {
            constexpr auto n = Domain::resolution;
            constexpr auto h = Domain::spacing;
            constexpr int width = n.x / 2 + 1;
            constexpr int size = width + n.y + n.z;
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= size) return;
            const int length = i < width ? n.x : i < width + n.y ? n.y : n.z;
            const int k = i < width ? i : i < width + n.y ? i - width : i - width - n.y;
            const double spacing = i < width ? h.x : i < width + n.y ? h.y : h.z;
            const double sine = sinpi(static_cast<double>(min(k, length - k)) / length);
            const double s = sine * sine;
            const double second = 4.0 * s / (spacing * spacing);
            const double correction = 1.0 + s / 6.0;
            table[static_cast<int>(PoissonStencil::Second) * size + i]     = static_cast<float>(second);
            table[static_cast<int>(PoissonStencil::DivGrad4) * size + i]   = static_cast<float>(second * correction * correction);
            table[static_cast<int>(PoissonStencil::Laplacian4) * size + i] = static_cast<float>(second * (1.0 + s / 3.0));
        }

        template <typename Domain>
        __global__ void solve_frequencies(cufftComplex* __restrict__ spectrum, const float* __restrict__ table, float* __restrict__ rhs_mean, float inverse_scale) {
            constexpr auto n = Domain::resolution;
            constexpr int width = n.x / 2 + 1;
            constexpr float normalization = static_cast<float>(1.0 / (static_cast<double>(n.x) * n.y * n.z));
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= width * n.y * n.z) return;
            const auto value = spectrum[i];
            if (i == 0) {
                *rhs_mean = value.x * normalization;
                spectrum[i] = {};
                return;
            }
            const int row = i / width;
            const float lambda = table[i % width] + table[width + row % n.y] + table[width + n.y + row / n.y];
            const float scale = inverse_scale / lambda;
            spectrum[i] = {value.x * scale, value.y * scale};
        }
    }

    template <typename GridType>
    struct PeriodicPoisson {
        using Domain = GridType;

    private:
        static constexpr auto n = Domain::resolution;
        static constexpr int width = n.x / 2 + 1;
        static constexpr int table_size = width + n.y + n.z;
        static constexpr int spectrum_size = width * n.y * n.z;
        static constexpr int threads = 256;

        cuda::buffer<float, cuda::mr::device_accessible> eigenvalues;

    public:
        RealFFT3D fft;
        cuda::buffer<float, cuda::mr::device_accessible> rhs_mean;

        PeriodicPoisson(cuda::stream_ref stream, cuda::device_memory_pool& pool)
            : eigenvalues(stream, pool.as_ref(), 3 * table_size, cuda::no_init),
              fft(n, stream),
              rhs_mean(stream, pool.as_ref(), 1, cuda::no_init) {
            detail::poisson_eigenvalues<Domain><<<(table_size + threads - 1) / threads, threads, 0, stream.get()>>>(eigenvalues.data());
        }

        template <PoissonStencil stencil, typename Read, typename Write>
            requires detail::PeriodicScalarView<Read, Domain> && detail::PeriodicScalarView<Write, Domain>
                  && detail::SameGrid<Read, Write> && (Read::Lattice::location == Write::Lattice::location)
        void solve(Read rhs, Write solution, float beta = 1.f) {
            constexpr int offset = static_cast<int>(stencil) * table_size;
            constexpr double count = static_cast<double>(n.x) * n.y * n.z;
            fft.forward(rhs.memory.data);
            detail::solve_frequencies<Domain><<<(spectrum_size + threads - 1) / threads, threads, 0, fft.stream.get()>>>(
                fft.spectrum, eigenvalues.data() + offset, rhs_mean.data(), static_cast<float>(1. / (count * beta)));
            fft.inverse(solution.memory.data);
        }

        template <PoissonStencil stencil, typename Write>
            requires detail::PeriodicScalarView<Write, Domain> && std::same_as<Write, typename Write::FieldType::WriteView>
        void solve(Write rhs_solution, float beta = 1.f) {
            solve<stencil>(rhs_solution, rhs_solution, beta);
        }
    };
}
#endif
