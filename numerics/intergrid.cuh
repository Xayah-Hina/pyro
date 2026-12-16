#ifndef PYRO_NUMERICS_INTERGRID_CUH
#define PYRO_NUMERICS_INTERGRID_CUH
#include "poisson.cuh"
#include <cuda/std/array>
#include <cuda/stream>
#include <type_traits>

namespace pyro {
    enum struct IntergridMethod : unsigned char { PiecewiseConstant, Trilinear };

    namespace detail {
        template <typename Fine, typename Coarse>
        concept AdjacentGrids = Fine::resolution.x == 2 * Coarse::resolution.x && Fine::resolution.y == 2 * Coarse::resolution.y && Fine::resolution.z == 2 * Coarse::resolution.z && Fine::spacing.x * 2 == Coarse::spacing.x && Fine::spacing.y * 2 == Coarse::spacing.y && Fine::spacing.z * 2 == Coarse::spacing.z && Fine::origin.x == Coarse::origin.x && Fine::origin.y == Coarse::origin.y && Fine::origin.z == Coarse::origin.z;

        template <bool restrict_to_coarse, typename Scheme, typename Read, typename Write, typename Add, typename Guard>
        __global__ void intergrid_cells(Scheme transfer, Read src, Write dst, Add add, Guard enabled) {
            if constexpr (!std::is_null_pointer_v<Guard>)
                if (!*enabled) return;
            constexpr auto n = Write::Lattice::active_box.extent;
            const int3 index = Block3D<32, 4, 2>::index();
            if (!Block3D<32, 4, 2>::contains(index, n)) return;
            float value = transfer.template gather<restrict_to_coarse>(src, index);
            if constexpr (!std::is_null_pointer_v<Add>) value += add.load(index);
            dst.store(index, value);
        }
    }

    template <typename Fine, typename Coarse, PeriodicAxes axes, IntergridMethod method>
        requires detail::AdjacentGrids<Fine, Coarse>
    struct Intergrid {
        static constexpr bool linear = method == IntergridMethod::Trilinear;

        constexpr explicit Intergrid(const BoundaryConditions& conditions) {
            if constexpr (linear && axes != PeriodicAxes::XYZ) {
                constexpr auto h = Coarse::spacing;
                constexpr float distance[]{.5f * h.x, .5f * h.y, .5f * h.z};
                for (int i = 0; i < 6; ++i) {
                    if (static_cast<int>(axes) & (1 << (i / 2))) continue;
                    const auto face = conditions.at(static_cast<Axis>(i / 2), static_cast<Side>(i % 2));
                    scale[i]        = face.affine(distance[i / 2], 0.f).scale;
                }
            }
        }

        template <bool restrict_to_coarse, typename Read>
        __device__ float gather(Read src, int3 index) const {
            return line<restrict_to_coarse, Axis::Z>(index.z, [&](int k) { return line<restrict_to_coarse, Axis::Y>(index.y, [&](int j) { return line<restrict_to_coarse, Axis::X>(index.x, [&](int i) { return src.load(i, j, k); }); }); });
        }

        template <detail::PoissonCell<Fine, axes, false> Read, detail::PoissonCell<Coarse, axes, true> Write, typename Guard>
        void restrict_residual(Read fine, Write coarse, cuda::stream_ref stream, Guard enabled) const {
            launch<true>(fine, coarse, nullptr, stream, enabled);
        }

        template <detail::PoissonCell<Coarse, axes, false> Read, detail::PoissonCell<Fine, axes, true> Write>
        void prolong(Read coarse, Write fine, cuda::stream_ref stream) const {
            launch<false>(coarse, fine, nullptr, stream, nullptr);
        }

        template <detail::PoissonCell<Coarse, axes, false> Read, detail::PoissonCell<Fine, axes, false> Add, detail::PoissonCell<Fine, axes, true> Write, typename Guard>
        void prolong_add(Read coarse, Add src, Write dst, cuda::stream_ref stream, Guard enabled) const {
            launch<false>(coarse, dst, src, stream, enabled);
        }

    private:
        cuda::std::array<float, linear && axes != PeriodicAxes::XYZ ? 6 : 0> scale{};

        template <bool restrict_to_coarse, Axis axis, typename Read>
        __device__ float line(int i, const Read& read) const {
            if constexpr (!linear) {
                if constexpr (restrict_to_coarse) return .5f * (read(2 * i) + read(2 * i + 1));
                else return read(i / 2);
            } else {
                using Geometry      = FieldAxis<Field<std::conditional_t<restrict_to_coarse, Fine, Coarse>, FP32, Location::Cell, Storage::Linear, axes, NoGhost>, axis>;
                const auto neighbor = [&](int j) {
                    constexpr int n = Geometry::length;
                    if constexpr (Geometry::periodic) {
                        return read(j < 0 ? n - 1 : j == n ? 0 : j);
                    } else {
                        constexpr int low  = 2 * static_cast<int>(axis);
                        const float weight = j < 0 ? scale[low] : j == n ? scale[low + 1] : 1.f;
                        return weight * read(j < 0 ? 0 : j == n ? n - 1 : j);
                    }
                };
                if constexpr (restrict_to_coarse) {
                    const float inner = read(2 * i) + read(2 * i + 1);
                    const float outer = neighbor(2 * i - 1) + neighbor(2 * i + 2);
                    return .125f * fmaf(3.f, inner, outer);
                } else {
                    const int center = i / 2;
                    return .25f * fmaf(3.f, read(center), neighbor(center + ((i & 1) ? 1 : -1)));
                }
            }
        }

        template <bool restrict_to_coarse, typename Read, typename Write, typename Add, typename Guard>
        void launch(Read src, Write dst, Add add, cuda::stream_ref stream, Guard enabled) const {
            constexpr auto n      = Write::Lattice::active_box.extent;
            constexpr auto block  = Block3D<32, 4, 2>::threads;
            constexpr auto blocks = Block3D<32, 4, 2>::blocks(n);
            detail::intergrid_cells<restrict_to_coarse><<<blocks, block, 0, stream.get()>>>(*this, src, dst, add, enabled);
        }
    };
}
#endif
