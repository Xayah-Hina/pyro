#ifndef PYRO_FLUID_MOMENTUM_CUH
#define PYRO_FLUID_MOMENTUM_CUH
#include "flux.cuh"
#include <algorithm>
#include <cstddef>
#include <cuda/stream>
#include <type_traits>

namespace pyro {
    template <Reconstruction scheme, Convection form, Slope slope, FluxStorage storage, bool fused>
        requires (form == Convection::Conservative || scheme == Reconstruction::Central)
    struct Momentum {
        using Op = Flux<scheme, slope, storage, FluxLimit::None, form, FaceIntegration::Product, 2>;

        template <typename Velocity>
        static constexpr std::size_t byte_count(bool budget) {
            const auto bytes = [budget]<typename Lattice>() { return Op::template Workspace<Lattice>::required_bytes(budget); };
            if constexpr (Velocity::is_packed) return bytes.template operator()<typename Velocity::Packed>();
            else return std::max({bytes.template operator()<typename Velocity::X>(), bytes.template operator()<typename Velocity::Y>(), bytes.template operator()<typename Velocity::Z>()});
        }

        struct Fused {
            template <typename Old, typename Read, typename Write, typename Faces>
            __device__ static void run(int3 p, Old initial, Read src, Write dst, Faces faces, Stage stage, float dt) {
                const auto a      = initial.load(p);
                const auto b      = src.load(p);
                const auto update = [&]<Axis axis>() {
                    const auto channel = Channel<axis, Read>::select(src);
                    const typename Op::template Transport<std::remove_cv_t<decltype(channel)>, Faces> op{channel, faces, {}, {}};
                    return stage.update(FieldAxis<typename Read::Lattice, axis>::component(a), FieldAxis<typename Read::Lattice, axis>::component(b), dt * op.rate(p));
                };
                dst.store(p, {update.template operator()<Axis::X>(), update.template operator()<Axis::Y>(), update.template operator()<Axis::Z>()});
            }
        };

        template <typename Old, typename Read, typename Write, typename Faces>
        static void apply(Old initial, Read src, Write dst, Faces faces, Stage stage, float dt, std::byte* scratch, cuda::stream_ref stream, const BoundaryValues<float3>& exterior, unsigned walls, Budget* budget) {
            if constexpr (fused && Read::FieldType::collocated && Read::FieldType::periodic == PeriodicAxes::XYZ && storage == FluxStorage::Recomputed) {
                if (!budget) {
                    ControlVolume<typename Read::Lattice>::template launch<Fused>(stream, initial, src, dst, faces, stage, dt);
                    return;
                }
            }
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
