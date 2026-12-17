#ifndef PYRO_FLUID_MOMENTUM_CUH
#define PYRO_FLUID_MOMENTUM_CUH
#include "flux.cuh"
#include <algorithm>
#include <cstddef>
#include <cuda/stream>

namespace pyro {
    template <Reconstruction scheme, Convection form, Slope slope, FluxStorage storage>
        requires (form == Convection::Conservative || scheme == Reconstruction::Central)
    struct Momentum {
        using Op = Flux<scheme, slope, storage, FluxLimit::None, form>;

        template <typename Velocity>
        static constexpr std::size_t byte_count(bool budget) {
            const auto bytes = [budget]<typename Lattice>() { return Op::template Workspace<Lattice>::required_bytes(budget); };
            if constexpr (Velocity::is_packed) return bytes.template operator()<typename Velocity::Packed>();
            else return std::max({bytes.template operator()<typename Velocity::X>(), bytes.template operator()<typename Velocity::Y>(), bytes.template operator()<typename Velocity::Z>()});
        }

        template <typename Old, typename Read, typename Write, typename Faces>
        static void apply(Old initial, Read src, Write dst, Faces faces, Stage stage, float dt, std::byte* scratch, cuda::stream_ref stream, const BoundaryValues<float3>& exterior, unsigned walls, FluxBudget* budget) {
            const auto component = [&]<Axis axis>() {
                using Direction = FieldAxis<typename Faces::FieldType::X, axis>;
                const FluxBoundary bc{{Direction::component(exterior.x_low), Direction::component(exterior.x_high), Direction::component(exterior.y_low), Direction::component(exterior.y_high), Direction::component(exterior.z_low), Direction::component(exterior.z_high)}, walls};
                Op::apply(Channel<axis, Old>::select(initial), Channel<axis, Read>::select(src), Channel<axis, Write>::select(dst), faces, stage, dt, scratch, stream, bc, budget ? budget + int(axis) : nullptr, 0.f);
            };
            component.template operator()<Axis::X>();
            component.template operator()<Axis::Y>();
            component.template operator()<Axis::Z>();
        }
    };
}
#endif
