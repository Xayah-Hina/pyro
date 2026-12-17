#ifndef PYRO_FLUID_TIME_STEP_CUH
#define PYRO_FLUID_TIME_STEP_CUH
#include "flux.cuh"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cuda/buffer>
#include <cuda/memory_pool>
#include <cuda/stream>
#include <stdexcept>
#include <utility>

namespace pyro {
    struct StepLimits {
        float max_dt, displacement, outflow;
        float diffusion_rate{};
        bool unsplit{};
    };

    template <typename Faces, bool dual, int divergence_order>
    struct TimeStep {
        using Cell = Field<typename Faces::Domain, FP32, Location::Cell, Storage::Linear, Faces::periodic, NoGhost>;

        TimeStep(cuda::stream_ref stream, cuda::device_memory_pool& pool)
            : stream(stream),
              data(stream, pool.as_ref(), sizeof(Rates) + scratch_bytes, cuda::no_init),
              host(cuda::make_pinned_buffer<Rates>(stream, 1, cuda::no_init)) {}

        static float fixed(float dt, double remaining) { return static_cast<float>(std::min(double(dt), remaining)); }

        float adaptive(typename Faces::ReadView faces, StepLimits limits, double remaining) {
            auto* rates        = reinterpret_cast<Rates*>(data.data());
            const auto measure = [&]<typename Lattice>() { Reduction<Lattice>::template apply<false>(Measure<Lattice>{faces}, rates, data.data() + sizeof(Rates), stream, nullptr); };
            measure.template operator()<Cell>();
            if constexpr (dual) {
                measure.template operator()<typename Faces::X>();
                measure.template operator()<typename Faces::Y>();
                measure.template operator()<typename Faces::Z>();
            }
            const auto status = cudaMemcpyAsync(host.data(), rates, sizeof(Rates), cudaMemcpyDeviceToHost, stream.get());
            if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
            stream.sync();
            const auto r          = *host.data();
            const float flux_rate = std::max(r.cell, r.momentum) / limits.outflow;
            const float rate      = limits.unsplit ? flux_rate + limits.diffusion_rate : std::max(flux_rate, limits.diffusion_rate);
            const float inverse   = std::max({1.f / limits.max_dt, rate, r.displacement / limits.displacement});
            return fixed(1.f / inverse, remaining);
        }

        struct Rates {
            float displacement{}, cell{}, momentum{};

            __device__ void operator+=(Rates b) {
                displacement = fmaxf(displacement, b.displacement);
                cell         = fmaxf(cell, b.cell);
                momentum     = fmaxf(momentum, b.momentum);
            }
        };

        template <typename Lattice>
        struct Measure {
            using Partial = Rates;
            typename Faces::ReadView faces;

            __device__ void accumulate(Rates& rates, unsigned i) const {
                const int3 p    = ControlVolume<Lattice>::index(i);
                const auto part = [&]<Axis axis>() {
                    const float a = Interface<Lattice, axis>::velocity(faces, p) / FieldAxis<Lattice, axis>::spacing;
                    const float b = Interface<Lattice, axis>::velocity(faces, Interface<Lattice, axis>::right(p)) / FieldAxis<Lattice, axis>::spacing;
                    if constexpr (Lattice::location == Location::Cell) rates.displacement = fmaxf(rates.displacement, fmaxf(fabsf(a), fabsf(b)));
                    if constexpr (Lattice::location == Location::Cell && divergence_order != 2) {
                        const float lo = Interface<Lattice, axis>::template speed<divergence_order>(faces, p, 0u);
                        const float hi = Interface<Lattice, axis>::template speed<divergence_order>(faces, Interface<Lattice, axis>::right(p), 0u);
                        return (fmaxf(-lo, 0.f) + fmaxf(hi, 0.f)) / FieldAxis<Lattice, axis>::spacing;
                    }
                    return (fmaxf(-a, 0.f) + fmaxf(b, 0.f)) / ControlVolume<Lattice>::template fraction<axis>(p);
                };
                const float x = part.template operator()<Axis::X>();
                const float y = part.template operator()<Axis::Y>();
                const float z = part.template operator()<Axis::Z>();
                if constexpr (Lattice::location == Location::Cell) rates.cell = fmaxf(rates.cell, x + y + z);
                else rates.momentum = fmaxf(rates.momentum, x + y + z);
            }

            __device__ void finish(Rates r, Rates& out) const {
                if constexpr (Lattice::location == Location::Cell) out = r;
                else out += r;
            }
        };

    private:
        template <typename Lattice>
        using Reduction = TransformReduce<ControlVolume<Lattice>::count, 256, 4096>;

        static constexpr std::size_t scratch_bytes = [] {
            constexpr auto cell = Reduction<Cell>::template byte_count<Rates>;
            if constexpr (!dual) return cell;
            else return std::max({cell, Reduction<typename Faces::X>::template byte_count<Rates>, Reduction<typename Faces::Y>::template byte_count<Rates>, Reduction<typename Faces::Z>::template byte_count<Rates>});
        }();

        cuda::stream_ref stream;
        cuda::buffer<std::byte, cuda::mr::device_accessible> data;
        decltype(cuda::make_pinned_buffer<Rates>(std::declval<cuda::stream_ref>(), 1, cuda::no_init)) host;
    };
}
#endif
