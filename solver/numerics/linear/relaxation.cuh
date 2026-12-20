#ifndef PYRO_SOLVER_NUMERICS_LINEAR_RELAXATION_CUH
#define PYRO_SOLVER_NUMERICS_LINEAR_RELAXATION_CUH
#include "solver/core/block.cuh"
#include "solver/grid/types.cuh"
#include "system.cuh"
#include <concepts>
#include <cuda/cmath>
#include <cuda/launch>
#include <cuda/stream>
#include <type_traits>

namespace pyro {
    enum struct RelaxationMethod : unsigned char { Jacobi, WeightedJacobi, RedBlackGaussSeidel, RedBlackSOR };
    enum struct SweepOrder : unsigned char { RedBlack, BlackRed };
    enum struct ColorMapping : unsigned char { CompactX, FullGrid };

    namespace detail {
        template <typename View, typename Op>
        concept RelaxationInput = LinearVector<View, typename Op::Domain, Op::site, false>;

        template <ColorMapping mapping, bool zero_center, bool zero_neighbors, typename Scheme, typename Op, typename Rhs, typename Read, typename Write, typename Inverse, typename Guard>
        __global__ void relax_points(Block3D::Config config, Scheme scheme, Op op, Rhs rhs, Read src, Write dst, int color, Inverse inverse, Guard enabled) {
            if constexpr (!std::is_null_pointer_v<Guard>)
                if (!*enabled) return;
            constexpr auto n       = Op::Vector::active_box.extent;
            constexpr auto block   = Block3D::threads;
            constexpr bool compact = !Scheme::jacobi && mapping == ColorMapping::CompactX;
            int3 index             = cuda::gpu_thread.index_as<int>(cuda::grid, config);
            if constexpr (n.y % block.y != 0)
                if (index.y >= n.y) return;
            if constexpr (n.z % block.z != 0)
                if (index.z >= n.z) return;
            if constexpr (compact) index.x = 2 * index.x + ((index.y ^ index.z ^ color) & 1);
            if constexpr (n.x % (block.x * (compact ? 2 : 1)) != 0)
                if (index.x >= n.x) return;
            if constexpr (!Scheme::jacobi && !compact)
                if (((index.x ^ index.y ^ index.z) & 1) != color) return;

            if constexpr (requires { op.prescribed(index); }) {
                if (op.prescribed(index)) {
                    dst.store(index, rhs.load(index));
                    return;
                }
            }
            float center = 0.f;
            if constexpr (!zero_center) center = src.load(index);
            float correction;
            if constexpr (zero_neighbors) {
                correction = rhs.load(index) / op.diagonal(index);
            } else if constexpr (std::is_null_pointer_v<Inverse>) {
                if constexpr (requires { op.template row<zero_center>(src, index); }) {
                    const auto row = op.template row<zero_center>(src, index);
                    correction     = (rhs.load(index) - row.value) / row.diagonal;
                } else correction = op.residual(src, rhs, index) / op.diagonal(index);
            } else {
                correction = op.residual(src, rhs, index) * inverse.load(index);
            }
            if constexpr (Scheme::weighted) dst.store(index, fmaf(scheme.omega, correction, center));
            else dst.store(index, center + correction);
        }
    }

    template <RelaxationMethod method>
    struct Relaxation {
        static constexpr bool jacobi   = method == RelaxationMethod::Jacobi || method == RelaxationMethod::WeightedJacobi;
        static constexpr bool weighted = method == RelaxationMethod::WeightedJacobi || method == RelaxationMethod::RedBlackSOR;
        float omega                    = 1.f;

        constexpr Relaxation()
            requires (!weighted)
        = default;
        constexpr explicit Relaxation(float omega)
            requires weighted
            : omega(omega) {}

        template <bool zero, SweepOrder order, ColorMapping mapping, typename Op, detail::LinearRhs<typename Op::Domain, Op::site> Rhs, detail::RelaxationInput<Op> Read, detail::LinearVector<typename Op::Domain, Op::site, true> Write, typename Inverse, typename Guard>
            requires (jacobi || Op::site == Location::Cell) && (jacobi || (std::same_as<typename Read::FieldType, typename Write::FieldType>) ) && (std::is_null_pointer_v<Inverse> || (!zero && detail::RelaxationInput<Inverse, Op>) )
        void sweep(const Op& op, Rhs rhs, Read src, Write dst, cuda::stream_ref stream, Inverse inverse, Guard enabled) const {
            constexpr auto n      = Op::Vector::active_box.extent;
            constexpr auto layout = jacobi ? ColorMapping::FullGrid : mapping;
            constexpr int width   = layout == ColorMapping::CompactX ? cuda::ceil_div(n.x, 2) : n.x;
            constexpr auto config = Block3D::config({width, n.y, n.z});
            constexpr int first   = order == SweepOrder::RedBlack ? 0 : 1;
            cuda::launch(stream, config, detail::relax_points<layout, zero, zero, Relaxation, Op, Rhs, Read, Write, Inverse, Guard>, *this, op, rhs, src, dst, first, inverse, enabled);
            if constexpr (!jacobi) cuda::launch(stream, config, detail::relax_points<layout, zero, false, Relaxation, Op, Rhs, Read, Write, Inverse, Guard>, *this, op, rhs, src, dst, 1 - first, inverse, enabled);
        }

        template <typename Op, detail::RelaxationInput<Op> Rhs, typename Slots, detail::RelaxationInput<Op>... Inverse>
            requires jacobi && (sizeof...(Inverse) <= 1) && requires(Slots& slots) {
                { slots[0] } -> detail::LinearSolution<Op>;
            }
        [[nodiscard]] int run(const Op& op, Rhs rhs, Slots& slots, int current, int sweeps, cuda::stream_ref stream, Inverse... inverse) const {
            for (int i = 0; i < sweeps; ++i) {
                const int next = 1 - current;
                const auto src = slots[current].read_view();
                const auto dst = slots[next].write_view();
                if constexpr (sizeof...(Inverse)) sweep<false, SweepOrder::RedBlack, ColorMapping::CompactX>(op, rhs, src, dst, stream, inverse..., nullptr);
                else sweep<false, SweepOrder::RedBlack, ColorMapping::CompactX>(op, rhs, src, dst, stream, nullptr, nullptr);
                current = next;
            }
            return current;
        }

        template <SweepOrder order, ColorMapping mapping, typename Op, detail::RelaxationInput<Op> Rhs, detail::LinearSolution<Op> Field, detail::RelaxationInput<Op>... Inverse>
            requires (!jacobi && Op::site == Location::Cell) && (sizeof...(Inverse) <= 1)
        void run(const Op& op, Rhs rhs, Field& solution, int sweeps, cuda::stream_ref stream, Inverse... inverse) const {
            const auto src = solution.read_view();
            const auto dst = solution.write_view();
            for (int i = 0; i < sweeps; ++i) {
                if constexpr (sizeof...(Inverse)) sweep<false, order, mapping>(op, rhs, src, dst, stream, inverse..., nullptr);
                else sweep<false, order, mapping>(op, rhs, src, dst, stream, nullptr, nullptr);
            }
        }
    };
}
#endif
