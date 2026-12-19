#ifndef PYRO_SOLVER_NUMERICS_LINEAR_INTERGRID_CUH
#define PYRO_SOLVER_NUMERICS_LINEAR_INTERGRID_CUH
#include "solver/core/block.cuh"
#include "solver/grid/boundary.cuh"
#include "solver/grid/types.cuh"
#include "solver/numerics/types.cuh"
#include "system.cuh"
#include <cuda/launch>
#include <cuda/std/array>
#include <cuda/stream>
#include <type_traits>

namespace pyro {
    namespace detail {
        template <typename Fine, typename Coarse>
        concept AdjacentGrids = Fine::resolution.x == 2 * Coarse::resolution.x && Fine::resolution.y == 2 * Coarse::resolution.y && Fine::resolution.z == 2 * Coarse::resolution.z && Fine::spacing.x * 2 == Coarse::spacing.x && Fine::spacing.y * 2 == Coarse::spacing.y && Fine::spacing.z * 2 == Coarse::spacing.z && Fine::origin.x == Coarse::origin.x && Fine::origin.y == Coarse::origin.y && Fine::origin.z == Coarse::origin.z;

        template <bool restrict_to_coarse, typename Scheme, typename Read, typename Write, typename Add, typename Guard>
        __global__ void intergrid_samples(Block3D::Config config, Scheme transfer, Read src, Write dst, Add add, Guard enabled) {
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

    template <typename Fine, typename Coarse, IntergridMethod method, Location site>
        requires detail::AdjacentGrids<Fine, Coarse> && (site == Location::Cell || (site == Location::Vertex && method == IntergridMethod::Trilinear))
    struct Intergrid {
        static constexpr bool linear = method == IntergridMethod::Trilinear;

        constexpr explicit Intergrid(const BoundaryConditions& conditions) {
            if constexpr (site == Location::Vertex) {
                for (int i = 0; i < 6; ++i)
                    if (conditions.at(Axis(i / 2), Side(i % 2)).prescribed()) fixed |= 1u << i;
            } else if constexpr (linear) {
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
            if constexpr (site == Location::Vertex) {
                constexpr auto n     = restrict_to_coarse ? Coarse::resolution : Fine::resolution;
                const auto p         = index;
                const unsigned sides = (p.x == 0) | ((p.x == n.x) << 1) | ((p.y == 0) << 2) | ((p.y == n.y) << 3) | ((p.z == 0) << 4) | ((p.z == n.z) << 5);
                if (sides & fixed) return 0.f;
                // The integrated vertex equations use R = P^T / 8.
                if constexpr (restrict_to_coarse) {
                    constexpr auto n = Read::Lattice::active_box.extent;
                    float sum        = 0.f;
#pragma unroll
                    for (int z = -1; z <= 1; ++z) {
#pragma unroll
                        for (int y = -1; y <= 1; ++y) {
#pragma unroll
                            for (int x = -1; x <= 1; ++x) {
                                const int3 q{2 * p.x + x, 2 * p.y + y, 2 * p.z + z};
                                if (unsigned(q.x) >= n.x || unsigned(q.y) >= n.y || unsigned(q.z) >= n.z) continue;
                                sum += (x ? .5f : 1.f) * (y ? .5f : 1.f) * (z ? .5f : 1.f) * src.load(q);
                            }
                        }
                    }
                    return .125f * sum;
                } else {
                    float sum = 0.f;
                    for (int k = p.z / 2; k <= (p.z + 1) / 2; ++k)
                        for (int j = p.y / 2; j <= (p.y + 1) / 2; ++j)
                            for (int i = p.x / 2; i <= (p.x + 1) / 2; ++i) sum += src.load({i, j, k});
                    const int count = 1 << ((p.x & 1) + (p.y & 1) + (p.z & 1));
                    return sum / count;
                }
            } else return line<restrict_to_coarse, Axis::Z>(index.z, [&](int k) { return line<restrict_to_coarse, Axis::Y>(index.y, [&](int j) { return line<restrict_to_coarse, Axis::X>(index.x, [&](int i) { return src.load(i, j, k); }); }); });
        }

        template <detail::LinearVector<Fine, site, false> Read, detail::LinearVector<Coarse, site, true> Write, typename Guard>
        void restrict_residual(Read fine, Write coarse, cuda::stream_ref stream, Guard enabled) const {
            launch<true>(fine, coarse, nullptr, stream, enabled);
        }

        template <detail::LinearVector<Coarse, site, false> Read, detail::LinearVector<Fine, site, true> Write>
        void prolong(Read coarse, Write fine, cuda::stream_ref stream) const {
            launch<false>(coarse, fine, nullptr, stream, nullptr);
        }

        template <detail::LinearVector<Coarse, site, false> Read, detail::LinearVector<Fine, site, false> Add, detail::LinearVector<Fine, site, true> Write, typename Guard>
        void prolong_add(Read coarse, Add src, Write dst, cuda::stream_ref stream, Guard enabled) const {
            launch<false>(coarse, dst, src, stream, enabled);
        }

    private:
        unsigned fixed{};
        cuda::std::array<float, linear && site == Location::Cell ? 6 : 0> scale{};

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
            cuda::launch(stream, config, detail::intergrid_samples<restrict_to_coarse, Intergrid, Read, Write, Add, Guard>, *this, src, dst, add, enabled);
        }
    };
}
#endif
