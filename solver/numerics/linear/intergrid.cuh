#ifndef PYRO_SOLVER_NUMERICS_LINEAR_INTERGRID_CUH
#define PYRO_SOLVER_NUMERICS_LINEAR_INTERGRID_CUH
#include "poisson.cuh"
#include "solver/core/block.cuh"
#include "solver/grid/types.cuh"
#include "solver/numerics/types.cuh"
#include <cuda/launch>
#include <cuda/std/array>
#include <cuda/stream>
#include <type_traits>

namespace pyro {
    namespace detail {
        template <typename Fine, typename Coarse>
        concept AdjacentGrids = Fine::resolution.x == 2 * Coarse::resolution.x && Fine::resolution.y == 2 * Coarse::resolution.y && Fine::resolution.z == 2 * Coarse::resolution.z && Fine::spacing.x * 2 == Coarse::spacing.x && Fine::spacing.y * 2 == Coarse::spacing.y && Fine::spacing.z * 2 == Coarse::spacing.z && Fine::origin.x == Coarse::origin.x && Fine::origin.y == Coarse::origin.y && Fine::origin.z == Coarse::origin.z;

        template <bool restrict_to_coarse, typename Scheme, typename Read, typename Write, typename Add, typename Guard>
        __global__ void intergrid_cells(Block3D::Config config, Scheme transfer, Read src, Write dst, Add add, Guard enabled) {
            if constexpr (!std::is_null_pointer_v<Guard>)
                if (!*enabled) return;
            constexpr auto n = Write::Lattice::active_box.extent;
            const int3 index = cuda::gpu_thread.index_as<int>(cuda::grid, config);
            if (!Block3D::contains(index, n)) return;
            float value = transfer.template gather<restrict_to_coarse>(src, index);
            if constexpr (!std::is_null_pointer_v<Add>) value += add.load(index);
            dst.store(index, value);
        }
    }

    template <typename Fine, typename Coarse, IntergridMethod method>
        requires detail::AdjacentGrids<Fine, Coarse>
    struct Intergrid {
        static constexpr bool linear = method == IntergridMethod::Trilinear;

        constexpr explicit Intergrid(const BoundaryConditions& conditions) {
            if constexpr (linear) {
                constexpr auto h = Coarse::spacing;
                constexpr float distance[]{.5f * h.x, .5f * h.y, .5f * h.z};
                for (int i = 0; i < 6; ++i) {
                    const auto face = conditions.at(static_cast<Axis>(i / 2), static_cast<Side>(i % 2));
                    scale[i]        = face.affine(distance[i / 2], 0.f).scale;
                }
            }
        }

        template <bool restrict_to_coarse, typename Read>
        __device__ float gather(Read src, int3 index) const {
            return line<restrict_to_coarse, Axis::Z>(index.z, [&](int k) { return line<restrict_to_coarse, Axis::Y>(index.y, [&](int j) { return line<restrict_to_coarse, Axis::X>(index.x, [&](int i) { return src.load(i, j, k); }); }); });
        }

        template <detail::PoissonCell<Fine, false> Read, detail::PoissonCell<Coarse, true> Write, typename Guard>
        void restrict_residual(Read fine, Write coarse, cuda::stream_ref stream, Guard enabled) const {
            launch<true>(fine, coarse, nullptr, stream, enabled);
        }

        template <detail::PoissonCell<Coarse, false> Read, detail::PoissonCell<Fine, true> Write>
        void prolong(Read coarse, Write fine, cuda::stream_ref stream) const {
            launch<false>(coarse, fine, nullptr, stream, nullptr);
        }

        template <detail::PoissonCell<Coarse, false> Read, detail::PoissonCell<Fine, false> Add, detail::PoissonCell<Fine, true> Write, typename Guard>
        void prolong_add(Read coarse, Add src, Write dst, cuda::stream_ref stream, Guard enabled) const {
            launch<false>(coarse, dst, src, stream, enabled);
        }

    private:
        cuda::std::array<float, linear ? 6 : 0> scale{};

        template <bool restrict_to_coarse, Axis axis, typename Read>
        __device__ float line(int i, const Read& read) const {
            if constexpr (!linear) {
                if constexpr (restrict_to_coarse) return .5f * (read(2 * i) + read(2 * i + 1));
                else return read(i / 2);
            } else {
                using Geometry      = FieldAxis<Field<std::conditional_t<restrict_to_coarse, Fine, Coarse>, FP32, Location::Cell, Storage::Linear, NoGhost>, axis>;
                const auto neighbor = [&](int j) {
                    constexpr int n    = Geometry::length;
                    constexpr int low  = 2 * static_cast<int>(axis);
                    const float weight = j < 0 ? scale[low] : j == n ? scale[low + 1] : 1.f;
                    return weight * read(j < 0 ? 0 : j == n ? n - 1 : j);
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
            constexpr auto config = Block3D::config(Write::Lattice::active_box.extent);
            cuda::launch(stream, config, detail::intergrid_cells<restrict_to_coarse, Intergrid, Read, Write, Add, Guard>, *this, src, dst, add, enabled);
        }
    };
}
#endif
