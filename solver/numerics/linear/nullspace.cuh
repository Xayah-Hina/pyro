#ifndef PYRO_SOLVER_NUMERICS_LINEAR_NULLSPACE_CUH
#define PYRO_SOLVER_NUMERICS_LINEAR_NULLSPACE_CUH
#include "solver/core/reduction.cuh"
#include "solver/grid/field.cuh"
#include "solver/grid/types.cuh"
#include "solver/numerics/types.cuh"
#include <cfloat>
#include <concepts>
#include <cstddef>
#include <cub/block/block_reduce.cuh>
#include <cuda/launch>
#include <cuda/stream>
#include <type_traits>

namespace pyro {
    // Scale the compatibility test to cancellation in the original FP32 data.
    __device__ inline bool incompatible_mode(double sum, double norm) { return fabs(sum) > 64. * FLT_EPSILON * norm; }

    namespace detail {
        template <typename View, typename Domain, bool writable>
        concept MeanCell = FieldView<View, writable> && std::same_as<typename View::FieldType::Domain, Domain> && std::same_as<typename View::FieldType::Value, float> && (View::FieldType::location == Location::Cell);

        template <typename Mean, typename Write, typename T, typename Guard>
        __global__ void subtract_cell_mean(Write field, const T* mean, Guard enabled) {
            if constexpr (!std::is_null_pointer_v<Guard>)
                if (!*enabled) return;
            const unsigned i = cuda::gpu_thread.index(cuda::grid).x;
            if (i >= Mean::count) return;
            const int3 index = Mean::index(i);
            field.store(index, static_cast<float>(T(field.load(index)) - *mean));
        }
    }

    template <typename Domain, typename T, int threads, unsigned block_limit>
        requires (std::same_as<T, double> || std::same_as<T, float>)
    struct CellNullspace {
        static constexpr bool constant_only = true;
        static constexpr unsigned count     = Domain::template index_box<Location::Cell>().size();
        using Reduce                        = TransformReduce<count, threads, block_limit>;
        struct Moments {
            T total{}, norm{};
            __device__ void operator+=(Moments b) {
                total += b.total;
                norm += b.norm;
            }
        };
        static constexpr std::size_t scratch_bytes = Reduce::template byte_count<Moments>;
        template <typename Read>
        struct Compatibility {
            using Partial = Moments;
            Read field;
            SolveStatus* status;

            __device__ void accumulate(Moments& sum, unsigned i) const {
                const float b = field.load(index(i));
                sum.total += T(b);
                sum.norm += T(fabsf(b));
            }
            __device__ void finish(Moments sum, T& mean) const {
                mean    = sum.total / T(count);
                *status = incompatible_mode(sum.total, sum.norm) ? SolveStatus::IncompatibleRhs : SolveStatus::Success;
            }
        };

        template <detail::MeanCell<Domain, false> Read>
        static void project_residual(Read field, T* mean, std::byte* scratch, cuda::stream_ref stream, SolveStatus* status) {
            Reduce::template apply<false>(Compatibility<Read>{field, status}, mean, scratch, stream, nullptr);
        }

        __device__ static int3 index(unsigned i) {
            constexpr auto n   = Domain::resolution;
            const unsigned row = i / n.x;
            return {static_cast<int>(i % n.x), static_cast<int>(row % n.y), static_cast<int>(row / n.y)};
        }

        template <typename Read>
        struct Sum {
            using Partial = T;
            Read field;

            __device__ void accumulate(T& sum, unsigned i) const { sum += T(field.load(index(i))); }
            __device__ void finish(T sum, T& output) const { output = sum / T(count); }
        };

        template <detail::MeanCell<Domain, false> Read, typename Guard>
        static void compute(Read field, T* output, std::byte* workspace, cuda::stream_ref stream, Guard enabled) {
            Reduce::template apply<false>(Sum<Read>{field}, output, workspace, stream, enabled);
        }

        template <detail::MeanCell<Domain, true> Write, typename Guard>
        static void project_solution(Write field, T* output, std::byte* workspace, cuda::stream_ref stream, Guard enabled) {
            Reduce::template apply<false>(Sum<Write>{field}, output, workspace, stream, enabled);
            cuda::launch(stream, cuda::distribute<threads>(count), detail::subtract_cell_mean<CellNullspace, Write, T, Guard>, field, output, enabled);
        }
    };

    namespace detail {
        struct VertexMoment {
            double mode{}, constant{}, rhs{}, total{}, norm{};

            __device__ void operator+=(const VertexMoment& b) {
                mode += b.mode;
                constant += b.constant;
                rhs += b.rhs;
                total += b.total;
                norm += b.norm;
            }
        };

        // A mode alternating in two free axes is invisible to all three gradient
        // components. Each slice has its own amplitude in the remaining axis.
        template <bool dual, typename Op, typename View, typename Rhs>
        __global__ void vertex_moments(Op op, View field, Rhs rhs, VertexMoment* moments, const bool* enabled) {
            if (enabled && !*enabled) return;
            constexpr auto n = Op::n;
            const int m      = blockIdx.x;
            const int axis   = m <= n.x ? 0 : m <= n.x + n.y + 1 ? 1 : 2;
            const int plane  = m - (axis == 0 ? 0 : axis == 1 ? n.x + 1 : n.x + n.y + 2);
            const int width  = axis == 0 ? n.y : n.x;
            const int height = axis == 2 ? n.y : n.z;
            const int length = axis == 0 ? n.x : axis == 1 ? n.y : n.z;
            const int edge   = plane == 0 ? 0 : plane == length ? 1 : -1;
            if ((op.anchors & ~(1u << axis)) || (edge >= 0 && (op.pinned & (1u << (2 * axis + edge))))) {
                if (!threadIdx.x) moments[m] = {};
                return;
            }
            VertexMoment local;
            for (int i = threadIdx.x; i < (width + 1) * (height + 1); i += blockDim.x) {
                const int a = i % (width + 1), b = i / (width + 1);
                const int3 p        = axis == 0 ? int3{plane, a, b} : axis == 1 ? int3{a, plane, b} : int3{a, b, plane};
                const double parity = (a + b) & 1 ? -1. : 1.;
                const double value  = double(field.load(p)) * (dual ? 1.f : Op::Volume::weight(p));
                local.mode += parity * value;
                if (!axis) local.constant += value;
                if constexpr (!std::is_null_pointer_v<Rhs>) {
                    const float f = rhs.load(p);
                    local.rhs += parity * f;
                    local.norm += fabsf(f);
                    if (!axis) local.total += f;
                }
            }
            using Reduce = cub::BlockReduce<VertexMoment, 256>;
            __shared__ typename Reduce::TempStorage scratch;
            auto sum = Reduce(scratch).Reduce(local, [](VertexMoment a, const VertexMoment& b) {
                a += b;
                return a;
            });
            if (!threadIdx.x) {
                sum.mode /= (edge < 0 ? 1. : .5) * width * height;
                moments[m] = sum;
            }
        }

        template <typename Op>
        __global__ void finish_vertex_moments(Op op, VertexMoment* moments, SolveStatus* status, const bool* enabled) {
            if (enabled && !*enabled) return;
            constexpr auto n    = Op::n;
            constexpr int count = n.x + n.y + n.z + 3;
            double constant = 0., triple = 0., total = 0., norm = 0.;
            bool incompatible = false;
            for (int i = 0; i < count; ++i) {
                const auto m = moments[i];
                if (incompatible_mode(m.rhs, m.norm)) incompatible = true;
                if (i <= n.x) {
                    constant += m.constant;
                    triple += (i & 1 ? -1. : 1.) * (i == 0 || i == n.x ? .5 : 1.) * m.mode;
                    total += m.total;
                    norm += m.norm;
                }
            }
            if (!op.anchors && incompatible_mode(total, norm)) incompatible = true;
            if (status && incompatible && *status == SolveStatus::Success) *status = SolveStatus::IncompatibleRhs;
            moments[count].constant = op.anchors ? 0. : constant / (double(n.x) * n.y * n.z);
            moments[count].mode     = op.anchors ? 0. : triple / n.x;
        }

        template <bool dual, typename Op>
        struct SubtractVertexModes {
            template <typename Write>
            __device__ static void run(int3 p, Write x, const VertexMoment* moments, const bool* enabled) {
                if (enabled && !*enabled) return;
                constexpr auto n  = Op::n;
                const auto global = moments[n.x + n.y + n.z + 3];
                const float sx    = p.x & 1 ? -1.f : 1.f;
                const float sy    = p.y & 1 ? -1.f : 1.f;
                const float sz    = p.z & 1 ? -1.f : 1.f;
                // The fully alternating mode belongs to all three plane families.
                const double v = global.constant - 2. * sx * sy * sz * global.mode + sy * sz * moments[p.x].mode + sx * sz * moments[n.x + 1 + p.y].mode + sx * sy * moments[n.x + n.y + 2 + p.z].mode;
                x.store(p, static_cast<float>(x.load(p) - (dual ? Op::Volume::weight(p) : 1.f) * v));
            }
        };
    }

    template <typename Domain>
    struct VertexNullspace {
        static constexpr auto n                    = Domain::resolution;
        static constexpr bool constant_only        = false;
        static constexpr std::size_t scratch_bytes = (n.x + n.y + n.z + 4) * sizeof(detail::VertexMoment);
        template <typename Op, typename Write, typename Rhs = std::nullptr_t>
        static void project_residual(const Op& op, Write field, std::byte* scratch, cuda::stream_ref stream, Rhs rhs = nullptr, SolveStatus* status = nullptr, const bool* enabled = nullptr) {
            remove_modes<true>(op, field, scratch, stream, rhs, status, enabled);
        }
        template <typename Op, typename Write, typename Rhs = std::nullptr_t>
        static void project_solution(const Op& op, Write field, std::byte* scratch, cuda::stream_ref stream, Rhs rhs = nullptr, SolveStatus* status = nullptr, const bool* enabled = nullptr) {
            remove_modes<false>(op, field, scratch, stream, rhs, status, enabled);
        }

    private:
        template <bool dual, typename Op, typename Write, typename Rhs>
        static void remove_modes(const Op& op, Write field, std::byte* scratch, cuda::stream_ref stream, Rhs rhs, SolveStatus* status, const bool* enabled) {
            auto* moments         = reinterpret_cast<detail::VertexMoment*>(scratch);
            constexpr auto config = cuda::make_config(cuda::grid_dims<n.x + n.y + n.z + 3>(), cuda::block_dims<256>());
            cuda::launch(stream, config, detail::vertex_moments<dual, Op, Write, Rhs>, op, field, rhs, moments, enabled);
            cuda::launch(stream, cuda::distribute<1>(1), detail::finish_vertex_moments<Op>, op, moments, status, enabled);
            Op::Volume::template launch<detail::SubtractVertexModes<dual, Op>>(stream, field, moments, enabled);
        }
    };
}
#endif
