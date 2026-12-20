#ifndef PYRO_SOLVER_STEP_ADAPTIVE_STEP_CUH
#define PYRO_SOLVER_STEP_ADAPTIVE_STEP_CUH
#include "solver/core/memory.cuh"
#include "solver/core/reduction.cuh"
#include "solver/fluid/flux.cuh"
#include "solver/fluid/types.cuh"
#include "solver/grid/control_volume.cuh"
#include "solver/grid/field.cuh"
#include "solver/grid/grid.cuh"
#include "solver/grid/types.cuh"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cuda/algorithm>
#include <cuda/buffer>
#include <cuda/memory_pool>
#include <cuda/std/span>
#include <cuda/stream>
#include <utility>

namespace pyro {
    struct StepLimits {
        float max_dt, displacement, outflow;
        float stage_rate{}, split_rate{};
    };

    template <typename State>
    struct AdaptiveStep {
        using Carrier = typename State::Carrier;
        using Cell    = Field<typename Carrier::Domain, FP32, Location::Cell, Storage::Linear, NoGhost>;

        AdaptiveStep(cuda::stream_ref stream, cuda::device_memory_pool& pool)
            : stream(stream),
              data(stream, pool.as_ref(), sizeof(Rates) + scratch_bytes(), cuda::no_init),
              host(cuda::make_pinned_buffer<Rates>(stream, 1, cuda::no_init)) {}

        float adaptive(const auto& velocity, const auto& fields, StepLimits limits, double time, double remaining) {
            auto& state        = velocity.state;
            const auto carrier = state.trace_velocity(state.current);
            const auto read    = [&] {
                if constexpr (Carrier::vector_layout == VectorLayout::Cell) return carrier.velocity;
                else return carrier;
            }();
            fields.explicit_rates(time, limits.stage_rate, limits.split_rate);
            auto& diffusion    = velocity.split ? limits.split_rate : limits.stage_rate;
            diffusion          = std::max(diffusion, velocity.explicit_rate());
            auto* rates        = reinterpret_cast<Rates*>(data.data());
            const auto measure = [&]<typename Lattice>() { Reduction<Lattice>::template apply<false>(Measure<Lattice>{read}, rates, data.data() + sizeof(Rates), stream, nullptr); };
            measure.template operator()<Cell>();
            const bool face_flux = velocity.momentum && (State::arrangement == GridArrangement::MAC || state.advances_faces());
            const bool cell_flux = fields.cell_flux || (velocity.momentum && State::arrangement == GridArrangement::CellFace);
            if constexpr (Carrier::vector_layout == VectorLayout::MAC)
                if (face_flux) {
                    measure.template operator()<typename Carrier::X>();
                    measure.template operator()<typename Carrier::Y>();
                    measure.template operator()<typename Carrier::Z>();
                }
            cuda::copy_bytes(stream, cuda::std::span{rates, 1}, host, {.src_access_order = cuda::source_access_order::stream});
            stream.sync();
            auto r = *host.data();
            if constexpr (Carrier::vector_layout == VectorLayout::Cell) {
                constexpr auto inv = Carrier::Domain::inverse_spacing;
                const auto& u      = carrier.normal;
                r.displacement     = std::max({r.displacement, std::abs(u.x_low) * inv.x, std::abs(u.x_high) * inv.x, std::abs(u.y_low) * inv.y, std::abs(u.y_high) * inv.y, std::abs(u.z_low) * inv.z, std::abs(u.z_high) * inv.z});
            }
            float rate = limits.stage_rate;
            if (cell_flux || face_flux) rate += std::max(cell_flux ? r.cell_outflow : 0.f, face_flux ? r.face_outflow : 0.f) / limits.outflow;
            const float inverse = std::max({1.f / limits.max_dt, rate, limits.split_rate, r.displacement / limits.displacement});
            return static_cast<float>(std::min(double(1.f / inverse), remaining));
        }

        struct Rates {
            float displacement{}, cell_outflow{}, face_outflow{};

            __device__ void operator+=(Rates b) {
                displacement = fmaxf(displacement, b.displacement);
                cell_outflow = fmaxf(cell_outflow, b.cell_outflow);
                face_outflow = fmaxf(face_outflow, b.face_outflow);
            }
        };

        template <typename Lattice>
        struct Measure {
            using Partial = Rates;
            typename Carrier::ReadView carrier;

            __device__ void accumulate(Rates& rates, unsigned i) const {
                const int3 p = ControlVolume<Lattice>::index(i);
                if constexpr (Carrier::vector_layout == VectorLayout::Cell) {
                    const auto u       = carrier.load(p);
                    constexpr auto inv = Carrier::Domain::inverse_spacing;
                    rates.displacement = fmaxf(rates.displacement, fmaxf(fabsf(u.x) * inv.x, fmaxf(fabsf(u.y) * inv.y, fabsf(u.z) * inv.z)));
                } else {
                    const auto part = [&]<Axis axis>() {
                        const float a = Interface<Lattice, axis>::velocity(carrier, p) / FieldAxis<Lattice, axis>::spacing;
                        const float b = Interface<Lattice, axis>::velocity(carrier, Interface<Lattice, axis>::right(p)) / FieldAxis<Lattice, axis>::spacing;
                        if constexpr (Lattice::location == Location::Cell) rates.displacement = fmaxf(rates.displacement, fmaxf(fabsf(a), fabsf(b)));
                        return (fmaxf(-a, 0.f) + fmaxf(b, 0.f)) / ControlVolume<Lattice>::template fraction<axis>(p);
                    };
                    const float x = part.template operator()<Axis::X>();
                    const float y = part.template operator()<Axis::Y>();
                    const float z = part.template operator()<Axis::Z>();
                    if constexpr (Lattice::location == Location::Cell) rates.cell_outflow = fmaxf(rates.cell_outflow, x + y + z);
                    else rates.face_outflow = fmaxf(rates.face_outflow, x + y + z);
                }
            }

            __device__ void finish(Rates r, Rates& out) const {
                if constexpr (Lattice::location == Location::Cell) out = r;
                else out += r;
            }
        };

    private:
        template <typename Lattice>
        using Reduction = TransformReduce<ControlVolume<Lattice>::count, 256, 4096>;

        static constexpr std::size_t scratch_bytes() {
            constexpr auto cell = Reduction<Cell>::template byte_count<Rates>;
            if constexpr (Carrier::vector_layout == VectorLayout::Cell) return cell;
            else return std::max({cell, Reduction<typename Carrier::X>::template byte_count<Rates>, Reduction<typename Carrier::Y>::template byte_count<Rates>, Reduction<typename Carrier::Z>::template byte_count<Rates>});
        }

        cuda::stream_ref stream;
        cuda::device_buffer<std::byte> data;
        decltype(cuda::make_pinned_buffer<Rates>(std::declval<cuda::stream_ref>(), 1, cuda::no_init)) host;
    };
}
#endif
