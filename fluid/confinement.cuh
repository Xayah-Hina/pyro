#ifndef PYRO_FLUID_CONFINEMENT_CUH
#define PYRO_FLUID_CONFINEMENT_CUH
#include "../numerics/difference.cuh"
#include "force.cuh"
#include <cmath>
#include <cstddef>
#include <cuda/stream>
#include <optional>
#include <type_traits>

namespace pyro {
    enum struct VorticityStorage : unsigned char { Cached, Recomputed };

    namespace detail {
        template <VorticityStorage storage, typename Faces>
        struct ConfinementField {
            static constexpr auto axes   = Faces::FieldType::periodic;
            static constexpr bool cached = storage == VorticityStorage::Cached;
            using Cell                   = Field<typename Faces::FieldType::Domain, std::conditional_t<cached, FP32x4, FP32>, Location::Cell, Storage::Linear, axes, NoGhost>;

            Faces velocity;
            typename Cell::WriteView data;
            float strength, epsilon;

            template <Axis axis>
            static constexpr bool acts_on = true;

            template <Axis axis>
            __device__ static int3 cell(int3 p) {
                int& i = FieldAxis<Cell, axis>::component(p);
                if constexpr (FieldAxis<Cell, axis>::periodic) i = i < 0 ? FieldAxis<Cell, axis>::length - 1 : i == FieldAxis<Cell, axis>::length ? 0 : i;
                else i = min(max(i, 0), FieldAxis<Cell, axis>::length - 1);
                return p;
            }

            __device__ float3 curl(int3 index) const {
                const auto slope = [&]<Axis axis, Axis component>(auto face) {
                    return Difference<2>::template first<Placement::Collocated, false>(
                        [&](int delta) {
                            int3 p = index;
                            FieldAxis<Cell, axis>::component(p) += delta;
                            return Transfer<2>::template stencil<decltype(face)::Lattice::location, Location::Cell>(cell<axis>(p), [&](int3 q) {
                                if constexpr (FieldAxis<Cell, component>::periodic)
                                    if (FieldAxis<Cell, component>::component(q) == FieldAxis<Cell, component>::length) FieldAxis<Cell, component>::component(q) = 0;
                                return face.load(q);
                            });
                        },
                        1.f / FieldAxis<Cell, axis>::spacing);
                };
                return {slope.template operator()<Axis::Y, Axis::Z>(velocity.z) - slope.template operator()<Axis::Z, Axis::Y>(velocity.y), slope.template operator()<Axis::Z, Axis::X>(velocity.x) - slope.template operator()<Axis::X, Axis::Z>(velocity.z), slope.template operator()<Axis::X, Axis::Y>(velocity.y) - slope.template operator()<Axis::Y, Axis::X>(velocity.x)};
            }

            __device__ float3 acceleration(int3 index) const {
                const auto derivative = [&]<Axis axis>() {
                    return Difference<2>::template first<Placement::Collocated, false>(
                        [&](int delta) {
                            int3 p = index;
                            FieldAxis<Cell, axis>::component(p) += delta;
                            if constexpr (cached) return data.load(cell<axis>(p)).w;
                            else return data.load(cell<axis>(p));
                        },
                        1.f / FieldAxis<Cell, axis>::spacing);
                };
                const float x     = derivative.template operator()<Axis::X>();
                const float y     = derivative.template operator()<Axis::Y>();
                const float z     = derivative.template operator()<Axis::Z>();
                const float scale = strength / (sqrtf(x * x + y * y + z * z) + epsilon);
                const auto w      = [&] {
                    if constexpr (cached) {
                        const auto v = data.load(index);
                        return float3{v.x, v.y, v.z};
                    } else return curl(index);
                }();
                return {scale * (y * w.z - z * w.y), scale * (z * w.x - x * w.z), scale * (x * w.y - y * w.x)};
            }

            template <typename Lattice, Axis axis>
            __device__ float apply(int3 index, float u, float dt) const {
                const float a = Transfer<2>::template stencil<Location::Cell, Lattice::location>(index, [&](int3 p) {
                    const auto value = acceleration(cell<axis>(p));
                    return FieldAxis<Cell, axis>::component(value);
                });
                return fmaf(dt, a, u);
            }
        };

        template <typename FieldType>
        __global__ void compute_vorticity(FieldType field) {
            int3 index;
            if (!source_index(FieldType::Cell::active_box, index)) return;
            const auto w          = field.curl(index);
            const float magnitude = sqrtf(w.x * w.x + w.y * w.y + w.z * w.z);
            if constexpr (FieldType::cached) field.data.store(index, {w.x, w.y, w.z, magnitude});
            else field.data.store(index, magnitude);
        }
    }

    template <VorticityStorage storage>
    struct Confinement {
        float strength;
        float epsilon = 1.e-6f;
        std::optional<float> reference_length{};

        template <typename Faces>
        static constexpr std::size_t byte_count = detail::ConfinementField<storage, Faces>::Cell::Memory::byte_count;

        template <typename Faces>
        auto prepare(Faces faces, std::byte* workspace, cuda::stream_ref stream) const {
            constexpr auto n      = Faces::FieldType::Domain::resolution;
            constexpr auto b      = Block3D<32, 4, 2>::threads;
            constexpr auto blocks = Block3D<32, 4, 2>::blocks(n);
            const float h         = reference_length.value_or(Faces::FieldType::Domain::isotropic ? Faces::FieldType::Domain::spacing.x : std::cbrt(Faces::FieldType::Domain::cell_volume));
            detail::ConfinementField<storage, Faces> sample{faces, {{reinterpret_cast<typename detail::ConfinementField<storage, Faces>::Cell::Format::Element*>(workspace)}}, strength * h, epsilon};
            detail::compute_vorticity<<<blocks, b, 0, stream.get()>>>(sample);
            return sample;
        }
    };
}
#endif
