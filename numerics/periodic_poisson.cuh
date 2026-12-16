#ifndef PYRO_NUMERICS_PERIODIC_POISSON_CUH
#define PYRO_NUMERICS_PERIODIC_POISSON_CUH
#include "../core/fft.cuh"
#include "poisson.cuh"
#include <concepts>
#include <cuda/buffer>
#include <cuda/memory_pool>
#include <cuda/stream>
#include <cuda_runtime.h>

namespace pyro {
    namespace detail {
        template <typename View, typename Domain>
        concept PeriodicScalarView = ReadableField<View> && OnGrid<View, Domain, PeriodicAxes::XYZ> && std::same_as<typename View::FieldType::Format, FP32> && std::same_as<typename View::FieldType::GhostLayers, NoGhost> && (View::FieldType::layout != Storage::Array) && (View::FieldType::Memory::stride_x == 1) && (View::FieldType::Memory::stride_y == Domain::resolution.x) && (View::FieldType::Memory::stride_z == Domain::resolution.x * Domain::resolution.y);

        template <typename Domain>
        __global__ void poisson_eigenvalues(float* table) {
            constexpr auto n    = Domain::resolution;
            constexpr auto h    = Domain::spacing;
            constexpr int width = n.x / 2 + 1;
            constexpr int size  = width + n.y + n.z;
            const int i         = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= size) return;
            const int length                                               = i < width ? n.x : i < width + n.y ? n.y : n.z;
            const int k                                                    = i < width ? i : i < width + n.y ? i - width : i - width - n.y;
            const double spacing                                           = i < width ? h.x : i < width + n.y ? h.y : h.z;
            const double sine                                              = sinpi(static_cast<double>(min(k, length - k)) / length);
            const double s                                                 = sine * sine;
            const double second                                            = 4.0 * s / (spacing * spacing);
            const double correction                                        = 1.0 + s / 6.0;
            table[static_cast<int>(PoissonStencil::Second) * size + i]     = static_cast<float>(second);
            table[static_cast<int>(PoissonStencil::DivGrad4) * size + i]   = static_cast<float>(second * correction * correction);
            table[static_cast<int>(PoissonStencil::Laplacian4) * size + i] = static_cast<float>(second * (1.0 + s / 3.0));
        }

        template <typename Domain>
        __global__ void solve_frequencies(cufftComplex* __restrict__ spectrum, const float* __restrict__ table, float* __restrict__ rhs_mean, float inverse_scale) {
            constexpr auto n              = Domain::resolution;
            constexpr int width           = n.x / 2 + 1;
            constexpr float normalization = static_cast<float>(1.0 / (static_cast<double>(n.x) * n.y * n.z));
            const int i                   = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= width * n.y * n.z) return;
            const auto value = spectrum[i];
            if (i == 0) {
                *rhs_mean   = value.x * normalization;
                spectrum[i] = {};
                return;
            }
            const int row      = i / width;
            const float lambda = table[i % width] + table[width + row % n.y] + table[width + n.y + row / n.y];
            const float scale  = inverse_scale / lambda;
            spectrum[i]        = {value.x * scale, value.y * scale};
        }

        template <typename Domain>
        __global__ void diffuse_frequencies(cufftComplex* spectrum, const float* table, float dt, float theta) {
            constexpr auto n    = Domain::resolution;
            constexpr int width = n.x / 2 + 1;
            const int i         = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= width * n.y * n.z) return;
            const int row     = i / width;
            const float k     = dt * (table[i % width] + table[width + row % n.y] + table[width + n.y + row / n.y]);
            const float scale = (1.f - (1.f - theta) * k) / ((1.f + theta * k) * (float(n.x) * n.y * n.z));
            const auto v      = spectrum[i];
            spectrum[i]       = {v.x * scale, v.y * scale};
        }
    }

    template <typename Domain>
    struct PeriodicPoisson {
        RealFFT3D plan;
        cuda::buffer<float, cuda::mr::device_accessible> rhs_mean;

        PeriodicPoisson(cuda::stream_ref stream, cuda::device_memory_pool& pool)
            : plan(n, stream),
              rhs_mean(stream, pool.as_ref(), 1, cuda::no_init),
              eigenvalues(stream, pool.as_ref(), 3 * table_size, cuda::no_init) {
            detail::poisson_eigenvalues<Domain><<<(table_size + threads - 1) / threads, threads, 0, stream.get()>>>(eigenvalues.data());
        }

        template <int order, detail::PeriodicScalarView<Domain> Read, detail::PeriodicScalarView<Domain> Write>
            requires (order == 2 || order == 4) && detail::WritableField<Write> && (Read::Lattice::location == Write::Lattice::location)
        void diffuse(Read src, Write dst, float diffusivity_dt, float theta) {
            constexpr int offset = order == 2 ? 0 : static_cast<int>(PoissonStencil::Laplacian4) * table_size;
            plan.forward(src.memory.data);
            detail::diffuse_frequencies<Domain><<<(spectrum_size + threads - 1) / threads, threads, 0, plan.stream.get()>>>(plan.spectrum, eigenvalues.data() + offset, diffusivity_dt, theta);
            plan.inverse(dst.memory.data);
        }

        template <PoissonStencil stencil, detail::PeriodicScalarView<Domain> Read, detail::PeriodicScalarView<Domain> Write>
            requires detail::WritableField<Write> && (Read::Lattice::location == Write::Lattice::location)
        void solve(Read rhs, Write solution, float beta) {
            constexpr int offset   = static_cast<int>(stencil) * table_size;
            constexpr double count = static_cast<double>(n.x) * n.y * n.z;
            plan.forward(rhs.memory.data);
            detail::solve_frequencies<Domain><<<(spectrum_size + threads - 1) / threads, threads, 0, plan.stream.get()>>>(plan.spectrum, eigenvalues.data() + offset, rhs_mean.data(), static_cast<float>(1. / (count * beta)));
            plan.inverse(solution.memory.data);
        }

        template <PoissonStencil stencil, detail::PeriodicScalarView<Domain> Write>
            requires detail::WritableField<Write>
        void solve(Write rhs_solution, float beta) {
            solve<stencil>(rhs_solution, rhs_solution, beta);
        }

    private:
        static constexpr auto n            = Domain::resolution;
        static constexpr int width         = n.x / 2 + 1;
        static constexpr int table_size    = width + n.y + n.z;
        static constexpr int spectrum_size = width * n.y * n.z;
        static constexpr int threads       = 256;

        cuda::buffer<float, cuda::mr::device_accessible> eigenvalues;
    };
}
#endif
