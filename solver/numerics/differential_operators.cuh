#ifndef PYRO_SOLVER_NUMERICS_DIFFERENTIAL_OPERATORS_CUH
#define PYRO_SOLVER_NUMERICS_DIFFERENTIAL_OPERATORS_CUH
#include "difference.cuh"
#include "solver/core/block.cuh"
#include "solver/grid/control_volume.cuh"
#include "solver/grid/field.cuh"
#include "solver/grid/types.cuh"
#include "solver/grid/vector_field.cuh"
#include <concepts>
#include <cuda/launch>
#include <cuda/std/array>
#include <cuda/std/bit>
#include <cuda/stream>
#include <cuda_runtime.h>
#include <type_traits>

namespace pyro {
    namespace detail {
        enum struct Operation : unsigned char { First, Second, Mixed, Gradient, Divergence, Curl, Laplacian };

        template <typename Scalar, typename Vector>
        concept ScalarVector = std::same_as<typename Scalar::FieldType::Value, float> && (Scalar::Lattice::location == ((Vector::FieldType::vector_layout == VectorLayout::Cell || Vector::FieldType::vector_layout == VectorLayout::MAC) ? Location::Cell : Location::Vertex));

        template <typename Scalar, typename Vector>
        concept VertexCell = std::same_as<typename Scalar::FieldType::Value, float> && (Scalar::Lattice::location == Location::Vertex && Vector::FieldType::vector_layout == VectorLayout::Cell);

        template <typename View>
        constexpr VectorLayout curl_layout = View::FieldType::vector_layout == VectorLayout::MAC  ? VectorLayout::Edge
                                           : View::FieldType::vector_layout == VectorLayout::Edge ? VectorLayout::MAC
                                                                                                  : View::FieldType::vector_layout;

        template <typename Ops, Operation op, Axis axis, Placement placement, Axis other, Placement other_placement, typename Read, typename Write, typename... BC>
        __global__ void apply_operator(Block3D::Config config, Read src, Write dst, BC... bc) {
            constexpr auto n = Write::Lattice::active_box.extent;
            const int3 index = cuda::gpu_thread.index_as<int>(cuda::grid, config);
            if (!Block3D::contains(index, n)) return;
            if constexpr (op == Operation::First) dst.store(index, Ops::template derivative<axis, placement>(src, index, bc...));
            if constexpr (op == Operation::Second) dst.store(index, Ops::template second_derivative<axis>(src, index, bc...));
            if constexpr (op == Operation::Mixed) dst.store(index, Ops::template mixed_derivative<axis, other, placement, other_placement>(src, index, bc...));
            if constexpr (op == Operation::Gradient) {
                if constexpr (VertexCell<Read, Write>) dst.store(index, Ops::template gradient<Location::Cell>(src, index));
                else dst.store(index, Ops::gradient(src, index, bc...));
            }
            if constexpr (op == Operation::Divergence) {
                if constexpr (VertexCell<Write, Read>) dst.store(index, Ops::template divergence<Location::Vertex>(src, index));
                else dst.store(index, Ops::divergence(src, index, bc...));
            }
            if constexpr (op == Operation::Curl) {
                if constexpr (std::is_void_v<typename Read::Lattice>) dst.store(index, Ops::template curl<axis>(src, index, bc...));
                else dst.store(index, Ops::curl(src, index, bc...));
            }
            if constexpr (op == Operation::Laplacian) dst.store(index, Ops::laplacian(src, index, bc...));
        }
    }

    template <int accuracy>
        requires (accuracy == 2 || accuracy == 4)
    struct DifferentialOperators {
        using Scheme = Difference<accuracy>;

        // Gradient of the trilinear vertex interpolant at a cell center.
        template <Location destination, typename View>
            requires (accuracy == 2 && destination == Location::Cell && View::Lattice::location == Location::Vertex)
        __device__ static float3 gradient(View field, int3 p) {
            constexpr auto h = View::FieldType::Domain::inverse_spacing;
            const float a    = field.load(p);
            const float b    = field.load({p.x + 1, p.y, p.z});
            const float c    = field.load({p.x, p.y + 1, p.z});
            const float d    = field.load({p.x + 1, p.y + 1, p.z});
            const float e    = field.load({p.x, p.y, p.z + 1});
            const float f    = field.load({p.x + 1, p.y, p.z + 1});
            const float g    = field.load({p.x, p.y + 1, p.z + 1});
            const float l    = field.load({p.x + 1, p.y + 1, p.z + 1});
            return {.25f * h.x * ((b - a) + (d - c) + (f - e) + (l - g)), .25f * h.y * ((c - a) + (d - b) + (g - e) + (l - f)), .25f * h.z * ((e - a) + (f - b) + (g - c) + (l - d))};
        }

        // Keep quarter-face contributions separate until boundary fluxes are included.
        template <typename View>
            requires (accuracy == 2 && View::FieldType::vector_layout == VectorLayout::Cell)
        __device__ static float3 vertex_flux(View velocity, int3 p) {
            constexpr auto n = View::FieldType::Domain::resolution;
            float3 u[8]{};
#pragma unroll
            for (int corner = 0; corner < 8; ++corner) {
                const int3 c{p.x - (corner & 1), p.y - ((corner >> 1) & 1), p.z - (corner >> 2)};
                if (unsigned(c.x) < n.x && unsigned(c.y) < n.y && unsigned(c.z) < n.z) u[corner] = velocity.load(c);
            }
            const float x = (u[0].x - u[1].x) + (u[2].x - u[3].x) + (u[4].x - u[5].x) + (u[6].x - u[7].x);
            const float y = (u[0].y - u[2].y) + (u[1].y - u[3].y) + (u[4].y - u[6].y) + (u[5].y - u[7].y);
            const float z = (u[0].z - u[4].z) + (u[1].z - u[5].z) + (u[2].z - u[6].z) + (u[3].z - u[7].z);
            return {.25f * x, .25f * y, .25f * z};
        }

        template <Location destination, typename View>
            requires (accuracy == 2 && destination == Location::Vertex && View::FieldType::vector_layout == VectorLayout::Cell)
        __device__ static float divergence(View velocity, int3 p) {
            using Vertex       = Field<typename View::FieldType::Domain, FP32, Location::Vertex, Storage::Linear, NoGhost>;
            const auto flux    = vertex_flux(velocity, p);
            constexpr auto inv = View::FieldType::Domain::inverse_spacing;
            return (flux.x * inv.x + flux.y * inv.y + flux.z * inv.z) / ControlVolume<Vertex>::weight(p);
        }

        template <Axis axis, Placement placement, typename View, typename... BC>
        __device__ static auto derivative(View field, int3 index, const BC&... bc) {
            constexpr int lo = Scheme::template lower<placement, FieldAxis<typename View::Lattice, axis>::on_grid>;
            constexpr int hi = Scheme::template upper<placement, FieldAxis<typename View::Lattice, axis>::on_grid>;
            return line<axis, lo, hi>(field, index, [](const auto& read) { return Scheme::template first<placement, FieldAxis<typename View::Lattice, axis>::on_grid>(read, 1.f / FieldAxis<typename View::Lattice, axis>::spacing); }, bc...);
        }

        template <Axis axis, typename View, typename... BC>
        __device__ static auto second_derivative(View field, int3 index, const BC&... bc) {
            return second<axis, false>(field, index, bc...);
        }

        template <Axis axis, Axis other, Placement placement, Placement other_placement, typename View, typename... BC>
            requires (axis != other)
        __device__ static auto mixed_derivative(View field, int3 index, const BC&... bc) {
            return Scheme::template first<placement, FieldAxis<typename View::Lattice, axis>::on_grid>(
                [&](int delta) {
                    int3 p = index;
                    FieldAxis<typename View::Lattice, axis>::component(p) += delta;
                    return derivative<other, other_placement>(field, p, bc...);
                },
                1.f / FieldAxis<typename View::Lattice, axis>::spacing);
        }

        template <typename View, typename... BC>
        __device__ static float3 gradient(View field, int3 index, const BC&... bc) {
            return {derivative<Axis::X, Placement::Collocated>(field, index, bc...), derivative<Axis::Y, Placement::Collocated>(field, index, bc...), derivative<Axis::Z, Placement::Collocated>(field, index, bc...)};
        }

        template <Axis axis, typename View, typename... BC>
        __device__ static float gradient(View field, int3 index, const BC&... bc) {
            return derivative<axis, Placement::Staggered>(field, index, bc...);
        }

        template <typename View, typename... BC>
        __device__ static float divergence(View field, int3 index, const BC&... bc) {
            if constexpr (std::is_void_v<typename View::Lattice>) {
                return derivative<Axis::X, Placement::Staggered>(field.x, index, bc[0]...) + derivative<Axis::Y, Placement::Staggered>(field.y, index, bc[1]...) + derivative<Axis::Z, Placement::Staggered>(field.z, index, bc[2]...);
            } else {
                return derivative<Axis::X, Placement::Collocated>(field, index, bc...).x + derivative<Axis::Y, Placement::Collocated>(field, index, bc...).y + derivative<Axis::Z, Placement::Collocated>(field, index, bc...).z;
            }
        }

        template <typename View, typename... BC>
            requires (!std::is_void_v<typename View::Lattice>)
        __device__ static float3 curl(View field, int3 index, const BC&... bc) {
            const auto dx = derivative<Axis::X, Placement::Collocated>(field, index, bc...);
            const auto dy = derivative<Axis::Y, Placement::Collocated>(field, index, bc...);
            const auto dz = derivative<Axis::Z, Placement::Collocated>(field, index, bc...);
            return {dy.z - dz.y, dz.x - dx.z, dx.y - dy.x};
        }

        template <Axis axis, typename View, typename... BC>
            requires std::is_void_v<typename View::Lattice>
        __device__ static float curl(View field, int3 index, const BC&... bc) {
            constexpr auto staggered = Placement::Staggered;
            if constexpr (axis == Axis::X) return derivative<Axis::Y, staggered>(field.z, index, bc[2]...) - derivative<Axis::Z, staggered>(field.y, index, bc[1]...);
            if constexpr (axis == Axis::Y) return derivative<Axis::Z, staggered>(field.x, index, bc[0]...) - derivative<Axis::X, staggered>(field.z, index, bc[2]...);
            if constexpr (axis == Axis::Z) return derivative<Axis::X, staggered>(field.y, index, bc[1]...) - derivative<Axis::Y, staggered>(field.x, index, bc[0]...);
        }

        template <typename View, typename... BC>
            requires (!std::is_void_v<typename View::Lattice>)
        __device__ static auto laplacian(View field, int3 index, const BC&... bc) {
            return sum_second<false>(field, index, bc...);
        }

        template <typename View>
            requires std::same_as<typename View::FieldType::Value, float>
        __device__ static float div_grad(View field, int3 index) {
            return sum_second<true>(field, index);
        }

        template <Axis axis, Placement placement, detail::ReadableField Read, detail::WritableField Write, typename... BC>
            requires detail::SameGrid<Read, Write> && (Write::Lattice::location == Scheme::destination(Read::Lattice::location, axis, placement))
        static void derivative(Read src, Write dst, cuda::stream_ref stream, const BC&... bc) {
            launch<detail::Operation::First, axis, placement, Axis::Y, placement>(src, dst, stream, bc...);
        }

        template <Axis axis, detail::ReadableField Read, detail::WritableField Write, typename... BC>
            requires detail::SameGrid<Read, Write> && (Read::Lattice::location == Write::Lattice::location)
        static void second_derivative(Read src, Write dst, cuda::stream_ref stream, const BC&... bc) {
            launch<detail::Operation::Second, axis, Placement::Collocated, Axis::Y, Placement::Collocated>(src, dst, stream, bc...);
        }

        template <Axis axis, Axis other, Placement placement, Placement other_placement, detail::ReadableField Read, detail::WritableField Write, typename... BC>
            requires detail::SameGrid<Read, Write> && (axis != other) && (Write::Lattice::location == Scheme::destination(Scheme::destination(Read::Lattice::location, axis, placement), other, other_placement))
        static void mixed_derivative(Read src, Write dst, cuda::stream_ref stream, const BC&... bc) {
            launch<detail::Operation::Mixed, axis, placement, other, other_placement>(src, dst, stream, bc...);
        }

        template <detail::ReadableField Read, detail::WritableField Write, typename... BC>
            requires detail::SameGrid<Read, Write> && (detail::ScalarVector<Read, Write> || (accuracy == 2 && sizeof...(BC) == 0 && detail::VertexCell<Read, Write>) )
        static void gradient(Read src, Write dst, cuda::stream_ref stream, const BC&... bc) {
            if constexpr (std::is_void_v<typename Write::Lattice>) {
                derivative<Axis::X, Placement::Staggered>(src, dst.x, stream, bc...);
                derivative<Axis::Y, Placement::Staggered>(src, dst.y, stream, bc...);
                derivative<Axis::Z, Placement::Staggered>(src, dst.z, stream, bc...);
            } else launch<detail::Operation::Gradient, Axis::X, Placement::Collocated, Axis::Y, Placement::Collocated>(src, dst, stream, bc...);
        }

        template <detail::ReadableField Read, detail::WritableField Write, typename... BC>
            requires detail::SameGrid<Read, Write> && (detail::ScalarVector<Write, Read> || (accuracy == 2 && sizeof...(BC) == 0 && detail::VertexCell<Write, Read>) )
        static void divergence(Read src, Write dst, cuda::stream_ref stream, const BC&... bc) {
            launch<detail::Operation::Divergence, Axis::X, Placement::Collocated, Axis::Y, Placement::Collocated>(src, dst, stream, bc...);
        }

        template <detail::ReadableField Read, detail::WritableField Write, typename... BC>
            requires detail::SameGrid<Read, Write> && (Write::FieldType::vector_layout == detail::curl_layout<Read>)
        static void curl(Read src, Write dst, cuda::stream_ref stream, const BC&... bc) {
            if constexpr (std::is_void_v<typename Write::Lattice>) {
                launch<detail::Operation::Curl, Axis::X, Placement::Collocated, Axis::Y, Placement::Collocated>(src, dst.x, stream, bc...);
                launch<detail::Operation::Curl, Axis::Y, Placement::Collocated, Axis::Y, Placement::Collocated>(src, dst.y, stream, bc...);
                launch<detail::Operation::Curl, Axis::Z, Placement::Collocated, Axis::Y, Placement::Collocated>(src, dst.z, stream, bc...);
            } else launch<detail::Operation::Curl, Axis::X, Placement::Collocated, Axis::Y, Placement::Collocated>(src, dst, stream, bc...);
        }

        template <detail::ReadableField Read, detail::WritableField Write, typename... BC>
            requires detail::SameGrid<Read, Write> && ((Read::Lattice::location == Write::Lattice::location) || (Read::FieldType::vector_layout == Write::FieldType::vector_layout))
        static void laplacian(Read src, Write dst, cuda::stream_ref stream, const BC&... bc) {
            if constexpr (std::is_void_v<typename Write::Lattice>) {
                laplacian(src.x, dst.x, stream, bc[0]...);
                laplacian(src.y, dst.y, stream, bc[1]...);
                laplacian(src.z, dst.z, stream, bc[2]...);
            } else launch<detail::Operation::Laplacian, Axis::X, Placement::Collocated, Axis::Y, Placement::Collocated>(src, dst, stream, bc...);
        }

    private:
        template <Axis axis, int lo, int hi, typename View, typename Apply, typename... BC>
        __device__ static auto line(View field, int3 index, const Apply& apply, const BC&... bc) {
            if constexpr (sizeof...(BC) != 0) {
                constexpr auto n = View::Lattice::active_box.extent;
                int3 start       = index;
                int3 end         = index;
                FieldAxis<typename View::Lattice, axis>::component(start) -= lo;
                FieldAxis<typename View::Lattice, axis>::component(end) += hi;
                if (start.x < 0 || start.y < 0 || start.z < 0 || end.x >= n.x || end.y >= n.y || end.z >= n.z) {
                    const auto extended = [&](const auto& boundary, const auto& values) {
                        return apply([&](int delta) {
                            int3 p = index;
                            FieldAxis<typename View::Lattice, axis>::component(p) += delta;
                            return boundary.load(field, p, values);
                        });
                    };
                    return extended(bc...);
                }
            }

            if constexpr (requires { field.memory.data; }) {
                constexpr int stride = axis == Axis::X ? 1 : axis == Axis::Y ? View::Lattice::Memory::stride_y : View::Lattice::Memory::stride_z;
                const int base       = field.offset(index);
                return apply([&](int delta) { return field.memory.load(base + delta * stride); });
            } else {
                return apply([&](int delta) {
                    int3 p = index;
                    FieldAxis<typename View::Lattice, axis>::component(p) += delta;
                    return field.load(p);
                });
            }
        }

        template <Axis axis, bool composed, typename View, typename... BC>
        __device__ static auto second(View field, int3 index, const BC&... bc) {
            constexpr int radius = composed ? Scheme::div_grad_radius : Scheme::radius;
            return line<axis, radius, radius>(field, index, [](const auto& read) { return Scheme::template second<composed>(read, 1.f / FieldAxis<typename View::Lattice, axis>::spacing); }, bc...);
        }

        template <bool composed, typename View, typename... BC>
        __device__ static auto sum_second(View field, int3 index, const BC&... bc) {
            constexpr int channels = field_channels<typename View::FieldType>;
            const auto x           = cuda::std::bit_cast<cuda::std::array<float, channels>>(second<Axis::X, composed>(field, index, bc...));
            const auto y           = cuda::std::bit_cast<cuda::std::array<float, channels>>(second<Axis::Y, composed>(field, index, bc...));
            const auto z           = cuda::std::bit_cast<cuda::std::array<float, channels>>(second<Axis::Z, composed>(field, index, bc...));
            cuda::std::array<float, channels> sum;
#pragma unroll
            for (int c = 0; c < channels; ++c) sum[c] = x[c] + y[c] + z[c];
            return cuda::std::bit_cast<typename View::FieldType::Value>(sum);
        }

        template <detail::Operation op, Axis axis, Placement placement, Axis other, Placement other_placement, typename Read, typename Write, typename... BC>
        static void launch(Read src, Write dst, cuda::stream_ref stream, const BC&... bc) {
            constexpr auto config = Block3D::config(Write::Lattice::active_box.extent);
            cuda::launch(stream, config, detail::apply_operator<DifferentialOperators, op, axis, placement, other, other_placement, Read, Write, BC...>, src, dst, bc...);
        }
    };
}
#endif
