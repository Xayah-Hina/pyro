#ifndef PYRO_SOLVER_NUMERICS_LINEAR_POISSON_CUH
#define PYRO_SOLVER_NUMERICS_LINEAR_POISSON_CUH
#include "nullspace.cuh"
#include "solver/core/block.cuh"
#include "solver/grid/boundary.cuh"
#include "solver/grid/control_volume.cuh"
#include "solver/grid/field.cuh"
#include "solver/grid/types.cuh"
#include "system.cuh"
#include <algorithm>
#include <concepts>
#include <cuda/launch>
#include <cuda/std/array>
#include <cuda/stream>
#include <type_traits>

namespace pyro {
    namespace detail {
        template <typename View, typename Domain>
        concept CellPoissonFaces = FieldView<View, false> && OnGrid<View, Domain> && (View::FieldType::vector_layout == VectorLayout::MAC) && std::same_as<typename View::FieldType::Format, FP32> && (View::FieldType::layout != Storage::Array);

        enum struct CellPoissonPass : unsigned char { Apply, Diagonal, InverseDiagonal, Rhs, Residual };

        template <CellPoissonPass pass, typename Op, typename Guard, typename Write, typename Read, typename... Extra>
        __global__ void cell_poisson_field(Block3D::Config config, Op op, Guard enabled, Write dst, Read src, Extra... extra) {
            if constexpr (!std::is_null_pointer_v<Guard>)
                if (!*enabled) return;
            constexpr auto n = Op::Domain::resolution;
            const int3 index = cuda::gpu_thread.index_as<int>(cuda::grid, config);
            if (!Block3D::contains(index, n)) return;
            if constexpr (pass == CellPoissonPass::Apply) dst.store(index, op.apply(src, index));
            if constexpr (pass == CellPoissonPass::Diagonal) dst.store(index, op.diagonal(index));
            if constexpr (pass == CellPoissonPass::InverseDiagonal) dst.store(index, 1.f / op.diagonal(index));
            if constexpr (pass == CellPoissonPass::Residual) dst.store(index, op.residual(src, extra..., index));
            if constexpr (pass == CellPoissonPass::Rhs) {
                const float shift = op.rhs_shift(index, extra...);
                if constexpr (std::same_as<Read, Write>)
                    if (shift == 0.f) return;
                dst.store(index, src.load(index) + shift);
            }
        }
    }

    template <typename GridType, typename Coefficient = void>
        requires (std::is_void_v<Coefficient> || std::same_as<Coefficient, float> || detail::CellPoissonFaces<Coefficient, GridType>)
    struct CellPoisson {
        using Domain               = GridType;
        static constexpr auto site = Location::Cell;
        using Vector               = Field<Domain, FP32, site, Storage::Linear, NoGhost>;
        using Beta                 = std::conditional_t<std::is_void_v<Coefficient>, std::integral_constant<int, 1>, Coefficient>;
        template <typename T, int threads, unsigned limit>
        using Nullspace = CellNullspace<Domain, T, threads, limit>;
        template <typename Grid>
        using Rebind                               = CellPoisson<Grid, Coefficient>;
        static constexpr bool constant_coefficient = std::is_void_v<Coefficient> || std::same_as<Coefficient, float>;
        static constexpr float jacobi_weight       = 2.f / 3.f;

        struct Row {
            float value;
            float diagonal;
        };

        bool has_constant_nullspace = true;
        bool singular() const { return has_constant_nullspace; }
        Beta beta;

        constexpr explicit CellPoisson(const BoundaryConditions& conditions)
            requires std::is_void_v<Coefficient>
            : CellPoisson(conditions, {}) {}

        constexpr CellPoisson(const BoundaryConditions& conditions, Beta coefficient)
            : beta(coefficient) {
            constexpr auto h = Domain::spacing;
            constexpr double spacing[]{h.x, h.y, h.z};
            for (int i = 0; i < 6; ++i) {
                const int axis     = i / 2;
                const auto rule    = conditions.at(static_cast<Axis>(axis), static_cast<Side>(i % 2));
                const double a     = rule.kind == Condition::Robin ? rule.a : rule.kind == Condition::Dirichlet;
                const double b     = rule.kind == Condition::Robin ? rule.b : rule.kind == Condition::Neumann;
                const double scale = spacing[axis] / (b + .5 * spacing[axis] * a);
                boundary[i]        = {static_cast<float>(a * scale), static_cast<float>(scale)};
                if (a != 0.) has_constant_nullspace = false;
            }
        }

        template <detail::LinearVector<Domain, site, false> Read>
        __device__ float apply(Read field, int3 index) const {
            return evaluate<false, false>(field, index).value;
        }

        __device__ float diagonal(int3 index) const { return evaluate<true, false>(nullptr, index).diagonal; }

        template <bool zero_center, detail::LinearVector<Domain, site, false> Read>
        __device__ Row row(Read field, int3 index) const {
            return evaluate<true, zero_center>(field, index);
        }

        template <Axis axis>
        __device__ float face_coefficient(int3 face) const {
            if constexpr (std::is_void_v<Coefficient>) return 1.f;
            else if constexpr (std::same_as<Coefficient, float>) return beta;
            else return FieldAxis<Vector, axis>::component(beta).load(face);
        }

        template <Axis axis, detail::LinearVector<Domain, site, false> Read>
        __device__ float face_correction(Read phi, int3 face, const BoundaryValues<float>& values) const {
            using Geometry          = FieldAxis<Vector, axis>;
            const float coefficient = face_coefficient<axis>(face);
            constexpr float inverse = 1.f / Geometry::spacing;
            const int i             = Geometry::component(face);
            if (i == 0 || i == Geometry::length) {
                const bool high = i != 0;
                const auto term = boundary[2 * static_cast<int>(axis) + high];
                const float g   = values.at(axis, high ? Side::High : Side::Low);
                if (high) --Geometry::component(face);
                const float normal = (term.rhs * g - term.diagonal * phi.load(face)) * inverse;
                return coefficient * (high ? normal : -normal);
            }
            int3 left                 = face;
            Geometry::component(left) = i - 1;
            return coefficient * ((phi.load(face) - phi.load(left)) * inverse);
        }

        __device__ float rhs_shift(int3 index, const BoundaryValues<float>& values) const {
            float shift           = 0.f;
            const auto axis_shift = [&]<Axis axis>() {
                constexpr int low = 2 * static_cast<int>(axis);
                const int i       = FieldAxis<Vector, axis>::component(index);
                if (i == 0) shift += weight<axis, Side::Low>(index) * boundary[low].rhs * values.at(axis, Side::Low);
                if (i == FieldAxis<Vector, axis>::length - 1) shift += weight<axis, Side::High>(index) * boundary[low + 1].rhs * values.at(axis, Side::High);
            };
            axis_shift.template operator()<Axis::X>();
            axis_shift.template operator()<Axis::Y>();
            axis_shift.template operator()<Axis::Z>();
            return shift;
        }

        template <detail::LinearVector<Domain, site, false> Read, detail::LinearRhs<Domain, site> Rhs>
        __device__ float residual(Read field, Rhs rhs, int3 index) const {
            return rhs.load(index) - apply(field, index);
        }

        template <detail::LinearVector<Domain, site, false> Read, detail::LinearVector<Domain, site, true> Write>
        void apply(Read field, Write dst, cuda::stream_ref stream) const {
            launch<detail::CellPoissonPass::Apply>(stream, nullptr, dst, field);
        }

        template <detail::LinearVector<Domain, site, true> Write>
        void diagonal(Write dst, cuda::stream_ref stream) const {
            launch<detail::CellPoissonPass::Diagonal>(stream, nullptr, dst, nullptr);
        }

        template <detail::LinearVector<Domain, site, true> Write>
        void inverse_diagonal(Write dst, cuda::stream_ref stream) const {
            launch<detail::CellPoissonPass::InverseDiagonal>(stream, nullptr, dst, nullptr);
        }

        template <detail::LinearVector<Domain, site, false> Read, detail::LinearVector<Domain, site, true> Write>
        void build_rhs(Read source, Write dst, const BoundaryValues<float>& values, cuda::stream_ref stream) const {
            launch<detail::CellPoissonPass::Rhs>(stream, nullptr, dst, source, values);
        }

        template <detail::LinearVector<Domain, site, true> Write>
        void build_rhs(Write rhs, const BoundaryValues<float>& values, cuda::stream_ref stream) const {
            launch<detail::CellPoissonPass::Rhs>(stream, nullptr, rhs, rhs, values);
        }

        template <detail::LinearVector<Domain, site, false> Read, detail::LinearRhs<Domain, site> Rhs, detail::LinearVector<Domain, site, true> Write, typename Guard>
        void residual(Read field, Rhs rhs, Write dst, cuda::stream_ref stream, Guard enabled) const {
            launch<detail::CellPoissonPass::Residual>(stream, enabled, dst, field, rhs);
        }

    private:
        struct BoundaryTerm {
            float diagonal;
            float rhs;
        };

        cuda::std::array<BoundaryTerm, 6> boundary{};

        template <Axis axis, Side side>
        __device__ float weight(int3 index) const {
            constexpr float inverse = 1.f / FieldAxis<Vector, axis>::spacing;
            constexpr float scale   = inverse * inverse;
            if constexpr (!constant_coefficient && side == Side::High) ++FieldAxis<Vector, axis>::component(index);
            return face_coefficient<axis>(index) * scale;
        }

        template <bool with_diagonal, bool zero_center, typename Read>
        __device__ Row evaluate(Read field, int3 index) const {
            constexpr bool with_value = !std::is_null_pointer_v<Read>;
            Row result{};
            int base{};
            float center{};
            if constexpr (with_value) {
                base = field.offset(index);
                if constexpr (!zero_center) center = field.memory.load(base);
            }

            const auto direction = [&]<Axis axis>() {
                using Geometry       = FieldAxis<Vector, axis>;
                constexpr int length = Geometry::length;
                const int i          = Geometry::component(index);
                const auto face      = [&]<Side side>() {
                    constexpr bool high = side == Side::High;
                    const bool end      = i == (high ? length - 1 : 0);
                    const float w       = weight<axis, side>(index);
                    if (end) {
                        constexpr int f = 2 * static_cast<int>(axis) + static_cast<int>(side);
                        const float d   = w * boundary[f].diagonal;
                        if constexpr (with_diagonal) result.diagonal += d;
                        if constexpr (with_value) result.value += d * center;
                        return;
                    }
                    if constexpr (with_diagonal) result.diagonal += w;
                    if constexpr (with_value) {
                        constexpr int stride = axis == Axis::X ? 1 : axis == Axis::Y ? Read::Lattice::Memory::stride_y : Read::Lattice::Memory::stride_z;
                        constexpr int step   = high ? stride : -stride;
                        result.value += w * (center - field.memory.load(base + step));
                    }
                };
                face.template operator()<Side::Low>();
                face.template operator()<Side::High>();
            };

            direction.template operator()<Axis::X>();
            direction.template operator()<Axis::Y>();
            direction.template operator()<Axis::Z>();
            return result;
        }

        template <detail::CellPoissonPass pass, typename... Args>
        void launch(cuda::stream_ref stream, Args... args) const {
            constexpr auto config = Block3D::config(Domain::resolution);
            cuda::launch(stream, config, detail::cell_poisson_field<pass, CellPoisson, Args...>, *this, args...);
        }
    };

    template <typename GridType>
    struct VertexPoisson {
        using Domain               = GridType;
        static constexpr auto site = Location::Vertex;
        using Vector               = Field<Domain, FP32, site, Storage::Linear, NoGhost>;
        using Volume               = ControlVolume<Vector>;
        template <typename T, int threads, unsigned limit>
        using Nullspace = VertexNullspace<Domain>;
        template <typename Grid>
        using Rebind                               = VertexPoisson<Grid>;
        static constexpr bool constant_coefficient = true;
        static constexpr float jacobi_weight       = [] {
            constexpr auto inv = Domain::inverse_spacing;
            constexpr float x = inv.x * inv.x, y = inv.y * inv.y, z = inv.z * inv.z;
            return (x + y + z) / (6.f * std::max({x, y, z}));
        }();
        static constexpr int3 n   = Domain::resolution;
        static constexpr auto inv = Domain::inverse_spacing;

        unsigned fixed{}, anchors{}, pinned{};
        float robin[6]{};
        float load_scale[6]{};

        constexpr explicit VertexPoisson(const BoundaryConditions& bc) {
            for (int i = 0; i < 6; ++i) {
                const auto rule = bc.at(Axis(i / 2), Side(i % 2));
                if (rule.prescribed()) {
                    fixed |= 1u << i;
                    load_scale[i] = rule.kind == Condition::Robin ? 1.f / rule.a : 1.f;
                } else {
                    load_scale[i] = rule.kind == Condition::Robin ? 1.f / rule.b : 1.f;
                    robin[i]      = rule.kind == Condition::Robin ? rule.a / rule.b : 0.f;
                }
                if (rule.prescribed() || robin[i] != 0.f) {
                    anchors |= 1u << (i / 2);
                    pinned |= 1u << i;
                }
            }
        }

        // A pair of unanchored axes admits alternating slice modes.
        bool singular() const { return (anchors & (anchors - 1u)) == 0; }

        __device__ static unsigned sides(int3 p) { return (p.x == 0) | ((p.x == n.x) << 1) | ((p.y == 0) << 2) | ((p.y == n.y) << 3) | ((p.z == 0) << 4) | ((p.z == n.z) << 5); }
        __device__ bool prescribed(int3 p) const { return (sides(p) & fixed) != 0; }

        __device__ float boundary_value(int3 p, const BoundaryValues<float>& values) const {
            const int i = __ffs(sides(p) & fixed) - 1;
            return values.at(Axis(i / 2), Side(i % 2)) * load_scale[i];
        }

        __device__ float boundary_diagonal(int3 p) const {
            const float x = p.x == 0 ? robin[0] : p.x == n.x ? robin[1] : 0.f;
            const float y = p.y == 0 ? robin[2] : p.y == n.y ? robin[3] : 0.f;
            const float z = p.z == 0 ? robin[4] : p.z == n.z ? robin[5] : 0.f;
            return 2.f * Volume::weight(p) * (x * inv.x + y * inv.y + z * inv.z);
        }

        __device__ float diagonal(int3 p) const {
            if (prescribed(p)) return 1.f;
            return .5f * Volume::weight(p) * (inv.x * inv.x + inv.y * inv.y + inv.z * inv.z) + boundary_diagonal(p);
        }

        template <detail::LinearVector<Domain, site, false> Read>
        __device__ float apply(Read x, int3 p) const {
            if (prescribed(p)) return x.load(p);
            const float center = x.load(p);
            if (p.x > 1 && p.y > 1 && p.z > 1 && p.x < n.x - 1 && p.y < n.y - 1 && p.z < n.z - 1) {
                return row<true>(p, center, [&](int3 q) { return x.load(q); });
            }
            return row<false>(p, center, [&](int3 q) { return prescribed(q) ? 0.f : x.load(q); }) + boundary_diagonal(p) * center;
        }

        __device__ float rhs_shift(int3 p, const BoundaryValues<float>& values) const {
            if (!fixed || (p.x > 1 && p.y > 1 && p.z > 1 && p.x < n.x - 1 && p.y < n.y - 1 && p.z < n.z - 1)) return 0.f;
            return -row<false>(p, 0.f, [&](int3 q) { return prescribed(q) ? boundary_value(q, values) : 0.f; });
        }

        template <detail::LinearVector<Domain, site, false> Read, detail::LinearRhs<Domain, site> Rhs>
        __device__ float residual(Read x, Rhs b, int3 p) const {
            return b.load(p) - apply(x, p);
        }

        struct Invert {
            template <typename Write>
            __device__ static void run(int3 p, VertexPoisson op, Write dst) {
                dst.store(p, 1.f / op.diagonal(p));
            }
        };

        template <detail::LinearVector<Domain, site, true> Write>
        void inverse_diagonal(Write dst, cuda::stream_ref stream) const {
            Volume::template launch<Invert>(stream, *this, dst);
        }

        struct Residual {
            template <typename Read, typename Rhs, typename Write>
            __device__ static void run(int3 p, VertexPoisson op, Read x, Rhs b, Write dst, const bool* enabled) {
                if (enabled && !*enabled) return;
                dst.store(p, op.prescribed(p) ? 0.f : op.residual(x, b, p));
            }
        };

        template <detail::LinearVector<Domain, site, false> Read, detail::LinearRhs<Domain, site> Rhs, detail::LinearVector<Domain, site, true> Write>
        void residual(Read x, Rhs b, Write dst, cuda::stream_ref stream, const bool* enabled) const {
            Volume::template launch<Residual>(stream, *this, x, b, dst, enabled);
        }

    private:
        // G^T G is the sum of three tensor products. In the derivative axis
        // use [-1,2,-1], in both transverse axes use [1,2,1]/4.
        template <bool interior, typename Sample>
        __device__ static float row(int3 p, float center, Sample sample) {
            const float fx = interior || (p.x && p.x != n.x) ? 2.f : 1.f;
            const float fy = interior || (p.y && p.y != n.y) ? 2.f : 1.f;
            const float fz = interior || (p.z && p.z != n.z) ? 2.f : 1.f;
            float result   = 0.f;
#pragma unroll(interior ? 3 : 1)
            for (int k = -1; k <= 1; ++k) {
#pragma unroll(interior ? 3 : 1)
                for (int j = -1; j <= 1; ++j) {
#pragma unroll(interior ? 3 : 1)
                    for (int i = -1; i <= 1; ++i) {
                        if (!i && !j && !k) continue;
                        const int3 q{p.x + i, p.y + j, p.z + k};
                        if constexpr (!interior)
                            if (unsigned(q.x) > n.x || unsigned(q.y) > n.y || unsigned(q.z) > n.z) continue;
                        const float weight      = (i ? 1.f : fx) * (j ? 1.f : fy) * (k ? 1.f : fz);
                        const float coefficient = (i ? -1.f : 1.f) * inv.x * inv.x + (j ? -1.f : 1.f) * inv.y * inv.y + (k ? -1.f : 1.f) * inv.z * inv.z;
                        result                  = fmaf(weight * coefficient, sample(q) - center, result);
                    }
                }
            }
            return result * .0625f;
        }
    };
}
#endif
