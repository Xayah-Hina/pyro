#ifndef PYRO_NUMERICS_RELAXATION_CUH
#define PYRO_NUMERICS_RELAXATION_CUH
#include "poisson.cuh"
#include <concepts>
#include <cuda/stream>
#include <type_traits>

namespace pyro {
    enum struct RelaxationMethod : unsigned char { Jacobi, WeightedJacobi, RedBlackGaussSeidel, RedBlackSOR };
    enum struct SweepOrder : unsigned char { RedBlack, BlackRed };
    enum struct ColorMapping : unsigned char { CompactX, FullGrid };

    namespace detail {
        template <typename View, typename Op>
        concept RelaxationInput = PoissonCell<View, typename Op::Domain, Op::periodic, false>;

        template <typename Field, typename Op>
        concept RelaxationField = requires(Field& field) {
            { field.read_view() } -> RelaxationInput<Op>;
            { field.write_view() } -> PoissonCell<typename Op::Domain, Op::periodic, true>;
        };

        template <typename Op>
        concept RedBlackOperator = (Op::stencil == PoissonStencil::Second) && (!(static_cast<int>(Op::periodic) & 1) || Op::Domain::resolution.x == 1 || Op::Domain::resolution.x % 2 == 0) && (!(static_cast<int>(Op::periodic) & 2) || Op::Domain::resolution.y == 1 || Op::Domain::resolution.y % 2 == 0) && (!(static_cast<int>(Op::periodic) & 4) || Op::Domain::resolution.z == 1 || Op::Domain::resolution.z % 2 == 0);

        template <ColorMapping mapping, bool zero_center, bool zero_neighbors, typename Scheme, typename Op, typename Rhs, typename Read, typename Write, typename Inverse, typename Guard>
        __global__ void relax_cells(Scheme scheme, Op op, Rhs rhs, Read src, Write dst, int color, Inverse inverse, Guard enabled) {
            if constexpr (!std::is_null_pointer_v<Guard>)
                if (!*enabled) return;
            constexpr auto n       = Op::Domain::resolution;
            constexpr auto block   = Block3D<32, 4, 2>::threads;
            constexpr bool compact = !Scheme::jacobi && mapping == ColorMapping::CompactX;
            int i                  = blockIdx.x * block.x + threadIdx.x;
            const int j            = blockIdx.y * block.y + threadIdx.y;
            const int k            = blockIdx.z * block.z + threadIdx.z;
            if constexpr (n.y % block.y != 0)
                if (j >= n.y) return;
            if constexpr (n.z % block.z != 0)
                if (k >= n.z) return;
            if constexpr (compact) i = 2 * i + ((j ^ k ^ color) & 1);
            if constexpr (n.x % (block.x * (compact ? 2 : 1)) != 0)
                if (i >= n.x) return;
            if constexpr (!Scheme::jacobi && !compact)
                if (((i ^ j ^ k) & 1) != color) return;

            const int3 index{i, j, k};
            float center = 0.f;
            if constexpr (!zero_center) center = src.load(index);
            float correction;
            if constexpr (zero_neighbors) {
                correction = rhs.load(index) / op.diagonal(index);
            } else if constexpr (std::is_null_pointer_v<Inverse>) {
                const auto row = op.template row<zero_center>(src, index);
                correction     = (rhs.load(index) - row.value) / row.diagonal;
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

        template <bool zero, SweepOrder order, ColorMapping mapping, typename Op, detail::PoissonRhs<typename Op::Domain, Op::periodic> Rhs, detail::RelaxationInput<Op> Read, detail::PoissonCell<typename Op::Domain, Op::periodic, true> Write, typename Inverse, typename Guard>
            requires (jacobi || (detail::RedBlackOperator<Op> && std::same_as<typename Read::FieldType, typename Write::FieldType>) ) && (std::is_null_pointer_v<Inverse> || (!zero && detail::RelaxationInput<Inverse, Op>) )
        void sweep(const Op& op, Rhs rhs, Read src, Write dst, cuda::stream_ref stream, Inverse inverse, Guard enabled) const {
            constexpr auto n      = Op::Domain::resolution;
            constexpr auto block  = Block3D<32, 4, 2>::threads;
            constexpr auto layout = jacobi ? ColorMapping::FullGrid : mapping;
            constexpr int width   = layout == ColorMapping::CompactX ? (n.x + 1) / 2 : n.x;
            constexpr auto blocks = Block3D<32, 4, 2>::blocks({width, n.y, n.z});
            constexpr int first   = order == SweepOrder::RedBlack ? 0 : 1;
            detail::relax_cells<layout, zero, zero><<<blocks, block, 0, stream.get()>>>(*this, op, rhs, src, dst, first, inverse, enabled);
            if constexpr (!jacobi) detail::relax_cells<layout, zero, false><<<blocks, block, 0, stream.get()>>>(*this, op, rhs, src, dst, 1 - first, inverse, enabled);
        }

        template <typename Op, detail::RelaxationInput<Op> Rhs, typename Slots, detail::RelaxationInput<Op>... Inverse>
            requires jacobi && (sizeof...(Inverse) <= 1) && requires(Slots& slots) {
                { slots[0] } -> detail::RelaxationField<Op>;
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

        template <SweepOrder order, ColorMapping mapping, detail::RedBlackOperator Op, detail::RelaxationInput<Op> Rhs, detail::RelaxationField<Op> Field, detail::RelaxationInput<Op>... Inverse>
            requires (!jacobi) && (sizeof...(Inverse) <= 1)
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
