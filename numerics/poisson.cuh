#ifndef PYRO_NUMERICS_POISSON_CUH
#define PYRO_NUMERICS_POISSON_CUH
#include "operators.cuh"
#include "../grid/boundary.cuh"
#include <concepts>
#include <cuda/std/array>
#include <cuda/stream>
#include <type_traits>

namespace pyro {
    enum struct PoissonStencil : unsigned char { Second, DivGrad4, Laplacian4 };
    enum struct InitialGuess : unsigned char { Zero, Existing };
    enum struct SolveStatus : unsigned char { Running, Converged, BudgetReached, IterationLimit, IncompatibleRhs, Breakdown };

    namespace detail {
        template <typename View, typename Domain, PeriodicAxes axes, bool writable = false>
        concept PoissonCell = std::same_as<View, typename View::FieldType::template View<writable>>
                           && std::same_as<typename View::FieldType::Domain, Domain>
                           && std::same_as<typename View::FieldType::Format, FP32>
                           && (View::FieldType::location == Location::Cell)
                           && (View::FieldType::periodic == axes)
                           && (View::FieldType::layout != Storage::Array);

        template <typename Read, typename T>
        struct ProjectedRhs {
            Read field;
            const T* mean;

            __device__ float load(int3 index) const { return static_cast<float>(T(field.load(index)) - *mean); }
        };

        template <typename View, typename Domain, PeriodicAxes axes>
        concept PoissonRhs = PoissonCell<View, Domain, axes> || requires(View rhs) {
            requires PoissonCell<decltype(rhs.field), Domain, axes>;
            requires std::same_as<View, ProjectedRhs<decltype(rhs.field), float>> || std::same_as<View, ProjectedRhs<decltype(rhs.field), double>>;
        };

        template <typename View, typename Domain, PeriodicAxes axes>
        concept PoissonFaces = std::same_as<View, typename View::FieldType::ReadView>
                            && std::same_as<typename View::FieldType::Domain, Domain>
                            && (View::FieldType::vector_layout == VectorLayout::MAC)
                            && (View::FieldType::periodic == axes)
                            && std::same_as<typename View::FieldType::X::Format, FP32>
                            && (View::FieldType::X::layout != Storage::Array);

        enum struct PoissonPass : unsigned char { Apply, Diagonal, InverseDiagonal, Rhs, Residual };

        template <PoissonPass pass, typename Op, typename Guard, typename Write, typename Read, typename... Extra>
        __global__ void poisson_field(Op op, Guard enabled, Write dst, Read src, Extra... extra) {
            if constexpr (!std::is_null_pointer_v<Guard>) if (!*enabled) return;
            constexpr auto n = Op::Domain::resolution;
            constexpr auto block = operator_threads;
            const int i = blockIdx.x * block.x + threadIdx.x;
            const int j = blockIdx.y * block.y + threadIdx.y;
            const int k = blockIdx.z * block.z + threadIdx.z;
            if constexpr (n.x % block.x != 0) if (i >= n.x) return;
            if constexpr (n.y % block.y != 0) if (j >= n.y) return;
            if constexpr (n.z % block.z != 0) if (k >= n.z) return;
            const int3 index{i, j, k};
            if constexpr (pass == PoissonPass::Apply) dst.store(index, op.apply(src, index));
            if constexpr (pass == PoissonPass::Diagonal) dst.store(index, op.diagonal(index));
            if constexpr (pass == PoissonPass::InverseDiagonal) dst.store(index, 1.f / op.diagonal(index));
            if constexpr (pass == PoissonPass::Residual) dst.store(index, op.residual(src, extra..., index));
            if constexpr (pass == PoissonPass::Rhs) {
                const float shift = op.rhs_shift(index, extra...);
                if constexpr (std::same_as<Read, Write>) if (shift == 0.f) return;
                dst.store(index, src.load(index) + shift);
            }
        }
    }

    template <typename GridType, PeriodicAxes axes, PoissonStencil scheme = PoissonStencil::Second, typename Coefficient = void>
        requires (scheme == PoissonStencil::Second || (axes == PeriodicAxes::XYZ && (scheme == PoissonStencil::DivGrad4 || scheme == PoissonStencil::Laplacian4)))
              && (std::is_void_v<Coefficient> || std::same_as<Coefficient, float> || (scheme == PoissonStencil::Second && detail::PoissonFaces<Coefficient, GridType, axes>))
    struct PoissonOperator {
        using Domain = GridType;
        using Beta = std::conditional_t<std::is_void_v<Coefficient>, std::integral_constant<int, 1>, Coefficient>;
        static constexpr PeriodicAxes periodic = axes;
        static constexpr PoissonStencil stencil = scheme;
        static constexpr int accuracy = scheme == PoissonStencil::Second ? 2 : 4;
        static constexpr bool constant_coefficient = std::is_void_v<Coefficient> || std::same_as<Coefficient, float>;

        struct Row {
            float value;
            float diagonal;
        };

        bool has_constant_nullspace = true;
        Beta beta;

        constexpr explicit PoissonOperator(const BoundaryConditions& conditions = {}) requires std::is_void_v<Coefficient>
            : PoissonOperator(conditions, {}) {}

        constexpr PoissonOperator(const BoundaryConditions& conditions, Beta coefficient) : beta(coefficient) {
            if constexpr (axes != PeriodicAxes::XYZ) {
                constexpr auto h = Domain::spacing;
                constexpr double spacing[]{h.x, h.y, h.z};
                for (int i = 0; i < 6; ++i) {
                    const int axis = i / 2;
                    if (static_cast<int>(axes) & (1 << axis)) continue;
                    const auto rule = conditions.at(static_cast<Axis>(axis), static_cast<Side>(i % 2));
                    const double a = rule.kind == Condition::Robin ? rule.a : rule.kind == Condition::Dirichlet;
                    const double b = rule.kind == Condition::Robin ? rule.b : rule.kind == Condition::Neumann;
                    const double scale = spacing[axis] / (b + .5 * spacing[axis] * a);
                    boundary[i] = {static_cast<float>(a * scale), static_cast<float>(scale)};
                    if (a != 0.) has_constant_nullspace = false;
                }
            }
        }

        template <detail::PoissonCell<Domain, axes> Read>
        __device__ float apply(Read field, int3 index) const {
            return evaluate<false>(field, index).value;
        }

        __device__ float diagonal(int3 index) const {
            return evaluate<true>(nullptr, index).diagonal;
        }

        template <bool zero_center = false, detail::PoissonCell<Domain, axes> Read>
            requires (!zero_center || scheme == PoissonStencil::Second)
        __device__ Row row(Read field, int3 index) const {
            return evaluate<true, zero_center>(field, index);
        }

        template <Axis axis>
        __device__ float face_coefficient(int3 face) const {
            if constexpr (std::is_void_v<Coefficient>) return 1.f;
            else if constexpr (std::same_as<Coefficient, float>) return beta;
            else return FieldAxis<Cell, axis>::component(beta).load(face);
        }

        template <Axis axis, detail::PoissonCell<Domain, axes> Read>
            requires (scheme != PoissonStencil::Laplacian4)
        __device__ float face_correction(Read phi, int3 face, const BoundaryValues<float>& values) const {
            using Geometry = FieldAxis<Cell, axis>;
            const float coefficient = face_coefficient<axis>(face);
            if constexpr (scheme == PoissonStencil::DivGrad4) {
                return coefficient * Operators<4>::template gradient<axis>(phi, face, Boundary<float>{}, BoundaryValues<float>{});
            } else {
                constexpr float inverse = 1.f / Geometry::spacing;
                const int i = Geometry::component(face);
                if constexpr (!Geometry::periodic) {
                    if (i == 0 || i == Geometry::length) {
                        const bool high = i != 0;
                        const auto term = boundary[2 * static_cast<int>(axis) + high];
                        const float g = values.at(axis, high ? Side::High : Side::Low, face);
                        if (high) --Geometry::component(face);
                        const float normal = (term.rhs * g - term.diagonal * phi.load(face)) * inverse;
                        return coefficient * (high ? normal : -normal);
                    }
                }
                int3 left = face;
                Geometry::component(left) = Geometry::periodic && i == 0 ? Geometry::length - 1 : i - 1;
                return coefficient * ((phi.load(face) - phi.load(left)) * inverse);
            }
        }

        template <Axis axis, typename Samples>
            requires (axes == PeriodicAxes::XYZ && scheme != PoissonStencil::Laplacian4)
        __device__ float face_correction(int3 face, const Samples& samples) const {
            constexpr float inverse = 1.f / FieldAxis<Cell, axis>::spacing;
            return face_coefficient<axis>(face) * Difference<accuracy>::template first<Placement::Staggered, false>(samples, inverse);
        }

        __device__ float rhs_shift(int3 index, const BoundaryValues<float>& values) const {
            float shift = 0.f;
            const auto axis_shift = [&]<Axis axis>() {
                using Geometry = FieldAxis<Cell, axis>;
                if constexpr (!Geometry::periodic) {
                    constexpr int low = 2 * static_cast<int>(axis);
                    const int i = Geometry::component(index);
                    if (i == 0) shift += weight<axis, Side::Low>(index) * boundary[low].rhs * values.at(axis, Side::Low, index);
                    if (i == Geometry::length - 1) shift += weight<axis, Side::High>(index) * boundary[low + 1].rhs * values.at(axis, Side::High, index);
                }
            };
            axis_shift.template operator()<Axis::X>();
            axis_shift.template operator()<Axis::Y>();
            axis_shift.template operator()<Axis::Z>();
            return shift;
        }

        template <detail::PoissonCell<Domain, axes> Read, detail::PoissonRhs<Domain, axes> Rhs>
        __device__ float residual(Read field, Rhs rhs, int3 index) const {
            return rhs.load(index) - apply(field, index);
        }

        template <detail::PoissonCell<Domain, axes> Read, detail::PoissonCell<Domain, axes, true> Write>
        void apply(Read field, Write dst, cuda::stream_ref stream) const {
            launch<detail::PoissonPass::Apply>(stream, nullptr, dst, field);
        }

        template <detail::PoissonCell<Domain, axes, true> Write>
        void diagonal(Write dst, cuda::stream_ref stream) const {
            launch<detail::PoissonPass::Diagonal>(stream, nullptr, dst, nullptr);
        }

        template <detail::PoissonCell<Domain, axes, true> Write>
        void inverse_diagonal(Write dst, cuda::stream_ref stream) const {
            launch<detail::PoissonPass::InverseDiagonal>(stream, nullptr, dst, nullptr);
        }

        template <detail::PoissonCell<Domain, axes> Read, detail::PoissonCell<Domain, axes, true> Write>
        void build_rhs(Read source, Write dst, const BoundaryValues<float>& values, cuda::stream_ref stream) const {
            launch<detail::PoissonPass::Rhs>(stream, nullptr, dst, source, values);
        }

        template <detail::PoissonCell<Domain, axes, true> Write>
        void build_rhs(Write rhs, const BoundaryValues<float>& values, cuda::stream_ref stream) const {
            if constexpr (axes != PeriodicAxes::XYZ) launch<detail::PoissonPass::Rhs>(stream, nullptr, rhs, rhs, values);
        }

        template <detail::PoissonCell<Domain, axes> Read, detail::PoissonRhs<Domain, axes> Rhs, detail::PoissonCell<Domain, axes, true> Write, typename Guard = std::nullptr_t>
        void residual(Read field, Rhs rhs, Write dst, cuda::stream_ref stream, Guard enabled = nullptr) const {
            launch<detail::PoissonPass::Residual>(stream, enabled, dst, field, rhs);
        }

    private:
        using Cell = Field<Domain, FP32, Location::Cell, Storage::Linear, axes>;

        struct BoundaryTerm {
            float diagonal;
            float rhs;
        };

        cuda::std::array<BoundaryTerm, axes == PeriodicAxes::XYZ ? 0 : 6> boundary{};

        template <Axis axis, Side side>
        __device__ float weight(int3 index) const {
            using Geometry = FieldAxis<Cell, axis>;
            constexpr float inverse = 1.f / Geometry::spacing;
            constexpr float scale = inverse * inverse;
            if constexpr (!constant_coefficient && side == Side::High) {
                int& i = Geometry::component(index);
                ++i;
                if constexpr (Geometry::periodic) if (i == Geometry::length) i = 0;
            }
            return face_coefficient<axis>(index) * scale;
        }

        template <bool with_diagonal, bool zero_center = false, typename Read>
        __device__ Row evaluate(Read field, int3 index) const {
            constexpr bool with_value = !std::is_null_pointer_v<Read>;
            Row result{};
            if constexpr (stencil == PoissonStencil::Second) {
                int base{};
                float center{};
                if constexpr (with_value) {
                    base = field.offset(index);
                    if constexpr (!zero_center) center = field.memory.load(base);
                }
                const auto direction = [&]<Axis axis>() {
                    using Geometry = FieldAxis<Cell, axis>;
                    constexpr int length = Geometry::length;
                    if constexpr (Geometry::periodic && length == 1) return;
                    const int i = Geometry::component(index);
                    const auto face = [&]<Side side>() {
                        constexpr bool high = side == Side::High;
                        [[maybe_unused]] const bool end = i == (high ? length - 1 : 0);
                        const float w = weight<axis, side>(index);
                        if constexpr (!Geometry::periodic) {
                            if (end) {
                                constexpr int f = 2 * static_cast<int>(axis) + static_cast<int>(side);
                                const float d = w * boundary[f].diagonal;
                                if constexpr (with_diagonal) result.diagonal += d;
                                if constexpr (with_value) result.value += d * center;
                                return;
                            }
                        }
                        if constexpr (with_diagonal) result.diagonal += w;
                        if constexpr (with_value) {
                            using Memory = typename Read::Lattice::Memory;
                            constexpr int stride = axis == Axis::X ? 1 : axis == Axis::Y ? Memory::stride_y : Memory::stride_z;
                            constexpr int step = high ? stride : -stride;
                            const int offset = Geometry::periodic && end ? (1 - length) * step : step;
                            result.value += w * (center - field.memory.load(base + offset));
                        }
                    };
                    face.template operator()<Side::Low>();
                    face.template operator()<Side::High>();
                };
                direction.template operator()<Axis::X>();
                direction.template operator()<Axis::Y>();
                direction.template operator()<Axis::Z>();
            } else {
                constexpr bool composed = stencil == PoissonStencil::DivGrad4;
                if constexpr (with_value) {
                    if constexpr (composed) result.value = -Operators<4>::div_grad(field, index, Boundary<float>{}, BoundaryValues<float>{});
                    else result.value = -Operators<4>::laplacian(field, index, Boundary<float>{}, BoundaryValues<float>{});
                }
                if constexpr (with_diagonal) {
                    const auto diagonal_axis = [&]<Axis axis>() {
                        using Geometry = FieldAxis<Cell, axis>;
                        const auto impulse = [](int delta) { return delta % Geometry::length == 0 ? 1.f : 0.f; };
                        return -Difference<4>::template second<composed>(impulse, 1.f / Geometry::spacing);
                    };
                    result.diagonal = diagonal_axis.template operator()<Axis::X>() + diagonal_axis.template operator()<Axis::Y>() + diagonal_axis.template operator()<Axis::Z>();
                }
                if constexpr (std::same_as<Coefficient, float>) {
                    if constexpr (with_value) result.value *= beta;
                    if constexpr (with_diagonal) result.diagonal *= beta;
                }
            }
            return result;
        }

        template <detail::PoissonPass pass, typename... Args>
        void launch(cuda::stream_ref stream, Args... args) const {
            constexpr auto n = Domain::resolution;
            constexpr auto block = detail::operator_threads;
            constexpr dim3 blocks{(n.x + block.x - 1) / block.x, (n.y + block.y - 1) / block.y, (n.z + block.z - 1) / block.z};
            detail::poisson_field<pass><<<blocks, block, 0, stream.get()>>>(*this, args...);
        }
    };
}
#endif
