#ifndef PYRO_SOLVER_FLUID_DIFFUSION_CUH
#define PYRO_SOLVER_FLUID_DIFFUSION_CUH
#include "flow_boundary.cuh"
#include "integration.cuh"
#include "solver/grid/control_volume.cuh"
#include "solver/grid/vector_field.cuh"
#include "solver/numerics/linear/helmholtz.cuh"
#include "solver/numerics/linear/krylov.cuh"
#include "solver/numerics/linear/solve_control.cuh"
#include "solver/numerics/types.cuh"
#include "types.cuh"
#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cuda/stream>
#include <type_traits>

namespace pyro {
    struct DiffusionBoundary {
        BoundaryConditions conditions{};
        BoundaryValues<float> start{}, end{};

        BoundaryValues<float> at(float t) const {
            if (t == 0.f) return start;
            if (t == 1.f) return end;
            return {std::lerp(start.x_low, end.x_low, t), std::lerp(start.x_high, end.x_high, t), std::lerp(start.y_low, end.y_low, t), std::lerp(start.y_high, end.y_high, t), std::lerp(start.z_low, end.z_low, t), std::lerp(start.z_high, end.z_high, t)};
        }

        static DiffusionBoundary velocity(const FlowConditions& flow, Axis component, const BoundaryValues<float>& old_values, const BoundaryValues<float>& new_values) {
            DiffusionBoundary result;
            const auto assign = [&](Axis axis, Side side, FaceCondition& condition, float& a, float& b) {
                if (component != axis) return;
                const auto face = flow.at(axis, side);
                if (face.fixes_normal_velocity()) condition = {Condition::Dirichlet};
                if (face.kind == FlowCondition::NormalVelocity) {
                    const float sign = FlowFace::normal_sign(side);
                    a                = sign * old_values.at(axis, side);
                    b                = sign * new_values.at(axis, side);
                }
            };
            auto& c = result.conditions;
            auto& a = result.start;
            auto& b = result.end;
            assign(Axis::X, Side::Low, c.x_low, a.x_low, b.x_low);
            assign(Axis::X, Side::High, c.x_high, a.x_high, b.x_high);
            assign(Axis::Y, Side::Low, c.y_low, a.y_low, b.y_low);
            assign(Axis::Y, Side::High, c.y_high, a.y_high, b.y_high);
            assign(Axis::Z, Side::Low, c.z_low, a.z_low, b.z_low);
            assign(Axis::Z, Side::High, c.z_high, a.z_high, b.z_high);
            return result;
        }
    };

    template <DiffusionMethod method, typename Real, LinearMethod... solver>
        requires ((method == DiffusionMethod::Explicit && std::is_void_v<Real> && sizeof...(solver) == 0) || (method != DiffusionMethod::Explicit && (std::same_as<Real, float> || std::same_as<Real, double>) && sizeof...(solver) == 1 && ((solver != LinearMethod::MGPCG && solver != LinearMethod::Multigrid) && ...)))
    struct Diffusion {
        static constexpr bool implicit = method != DiffusionMethod::Explicit;
        static constexpr bool cached   = ((solver == LinearMethod::CachedDiagonalPCG) || ...);
        using Report                   = std::conditional_t<implicit, KrylovReport<Real>, void>;
        static constexpr float theta   = !implicit ? 0.f : method == DiffusionMethod::CrankNicolson ? .5f : 1.f;

        template <typename Lattice>
        struct Workspace {
            using Volume    = ControlVolume<Lattice>;
            using Reduction = TransformReduce<Volume::count, 256, 4096>;

            static constexpr std::size_t solution_offset = implicit ? Volume::bytes : 0;
            static constexpr std::size_t inverse_offset  = solution_offset + Volume::bytes;
            static constexpr std::size_t solver_offset   = inverse_offset + (cached ? Volume::bytes : 0);
            static constexpr std::size_t required_bytes(bool balance) {
                std::size_t bytes = Volume::bytes;
                if constexpr (implicit) bytes = solver_offset + Krylov<typename Lattice::Domain, Real, 256, 4096, Lattice::location>::Workspace::byte_count;
                if (balance) bytes += Reduction::template byte_count<FluxBudget>;
                return bytes;
            }
        };

        template <typename Lattice>
        struct Solution {
            float* data;
            typename ControlVolume<Lattice>::Scalar::ReadView read_view() const { return {{data}}; }
            typename ControlVolume<Lattice>::Scalar::WriteView write_view() const { return {{data}}; }
        };

        float coefficient;
        DiffusionBoundary boundary{};

        struct Accumulate {
            template <typename Read, typename Write>
            __device__ static void run(int3 p, Read src, Write dst, Diffusion op, float dt, float time) {
                dst.store(p, fmaf(dt, op.spatial_rate(src, p, time), dst.load(p)));
            }
        };

        template <typename Read>
        __device__ float spatial_rate(Read src, int3 p, float time) const
            requires (!implicit)
        {
            const Helmholtz<typename Read::Lattice> op{boundary.conditions};
            const auto a = op.template row<Read, false>(src, p, boundary.start);
            if (a.fixed) return 0.f;
            const float b = op.template row<std::nullptr_t, false>(nullptr, p, boundary.end).load;
            return coefficient * (fmaf(time, b - a.load, a.load) - a.stiffness) / ControlVolume<typename Read::Lattice>::weight(p);
        }

        template <typename Lattice>
        float explicit_rate() const {
            if constexpr (implicit) return 0.f;
            else return Helmholtz<Lattice>{boundary.conditions}.explicit_rate(coefficient);
        }

        template <typename Read, typename Write>
        void apply(Read src, Write dst, float dt, std::byte* scratch, cuda::stream_ref stream) const
            requires (!implicit)
        {
            apply(src, dst, dt, scratch, stream, nullptr, nullptr, 0.f, 1.f, nullptr);
        }

        template <typename Read, typename Write, typename Iterations, typename Balance>
        void apply(Read src, Write dst, float dt, std::byte* scratch, cuda::stream_ref stream, Iterations budget, Report* report, float from, float to, Balance exchange) const {
            using Work        = Workspace<typename Read::Lattice>;
            const float scale = coefficient * dt;
            const Helmholtz<typename Read::Lattice> matrix{boundary.conditions, theta * scale};
            const Solution<typename Read::Lattice> rhs{reinterpret_cast<float*>(scratch)};
            float* inverse = nullptr;
            if constexpr (cached) inverse = reinterpret_cast<float*>(scratch + Work::inverse_offset);
            const DiffusionBoundary bc{boundary.conditions, boundary.at(from), boundary.at(to)};
            Work::Volume::template launch<Assemble>(stream, src, rhs.write_view(), matrix, scale, bc.start, bc.end, inverse);
            Solution<typename Read::Lattice> x{reinterpret_cast<float*>(scratch + Work::solution_offset)};
            if constexpr (implicit) {
                using Solver = Krylov<typename Read::Lattice::Domain, Real, 256, 4096, Read::Lattice::location>;
                typename Solver::Workspace work(scratch + Work::solver_offset);
                const auto solve = [&](auto diagonal) {
                    if constexpr (std::same_as<Iterations, FixedBudget>) {
                        Solver::template solve_fixed<solver..., InitialGuess::Zero>(matrix, rhs.read_view(), x, work, budget, report, stream, diagonal);
                    } else {
                        Solver::template solve_until<solver..., InitialGuess::Zero>(matrix, rhs.read_view(), x, work, budget, *report, stream, diagonal);
                    }
                };
                if constexpr (cached) solve(Solution<typename Read::Lattice>{inverse}.read_view());
                else solve(nullptr);
            }
            if constexpr (!std::is_null_pointer_v<Balance>) {
                const Exchange<Read, decltype(x.read_view())> op{src, x.read_view(), bc, coefficient};
                Work::Reduction::template apply<false>(op, exchange, scratch + Work::required_bytes(false), stream, nullptr);
            }
            Work::Volume::template launch<Copy>(stream, x.read_view(), dst);
        }

        struct Assemble {
            template <typename Read, typename Write, typename Op>
            __device__ static void run(int3 p, Read src, Write dst, Op op, float dt, BoundaryValues<float> old_values, BoundaryValues<float> new_values, float* inverse) {
                const auto old   = op.template row<Read, false>(src, p, old_values);
                const float q    = src.load(p);
                const float mass = Op::Volume::weight(p);
                const auto next  = op.template row<std::nullptr_t, false>(nullptr, p, new_values);
                if constexpr (cached) {
                    constexpr auto n                       = Op::Volume::n;
                    inverse[(p.z * n.y + p.y) * n.x + p.x] = next.fixed ? 1.f : 1.f / fmaf(op.tau, next.diagonal, mass);
                }
                float rhs = fmaf((1.f - theta) * dt, old.load - old.stiffness, mass * q);
                if constexpr (implicit) rhs = fmaf(op.tau, next.load, rhs);
                else rhs /= mass;
                dst.store(p, next.fixed ? next.load : rhs);
            }
        };

        struct Copy {
            template <typename Read, typename Write>
            __device__ static void run(int3 p, Read src, Write dst) {
                dst.store(p, src.load(p));
            }
        };

        template <typename Read, typename Solved>
        struct Exchange {
            using Partial = FluxBudget;
            Read old;
            Solved next;
            DiffusionBoundary boundary;
            float coefficient;

            __device__ void accumulate(FluxBudget& sum, unsigned i) const {
                static_assert(Read::Lattice::location == Location::Cell);
                const int3 p        = ControlVolume<typename Read::Lattice>::index(i);
                const double volume = Read::Lattice::Domain::cell_volume;
                const double q      = old.load(p);
                sum.mass += q * volume;
                const auto direction = [&]<Axis axis>(double& low, double& high) {
                    using Geometry  = FieldAxis<typename Read::Lattice, axis>;
                    const auto flux = [&](Side side) {
                        const auto rule    = boundary.conditions.at(axis, side);
                        const auto a       = rule.affine(.5f * Geometry::spacing, boundary.start.at(axis, side));
                        const auto b       = rule.affine(.5f * Geometry::spacing, boundary.end.at(axis, side));
                        const double left  = (1. - a.scale) * q - a.bias;
                        const double right = (1. - b.scale) * next.load(p) - b.bias;
                        return coefficient * volume * ((1. - theta) * left + theta * right) / (double(Geometry::spacing) * Geometry::spacing);
                    };
                    if (Geometry::component(p) == 0) low += flux(Side::Low);
                    if (Geometry::component(p) == Geometry::count - 1) high += flux(Side::High);
                };
                direction.template operator()<Axis::X>(sum.low_x, sum.high_x);
                direction.template operator()<Axis::Y>(sum.low_y, sum.high_y);
                direction.template operator()<Axis::Z>(sum.low_z, sum.high_z);
            }

            __device__ void finish(FluxBudget sum, FluxBudget& result) const { result = sum; }
        };
    };

    template <typename Operator>
    struct Viscosity {
        using Report                   = typename Operator::Report;
        static constexpr bool implicit = Operator::implicit;
        std::array<Operator, 3> components;

        Viscosity(float nu, const FlowConditions& flow, const BoundaryValues<float>& start, const BoundaryValues<float>& end)
            : components{{{nu, DiffusionBoundary::velocity(flow, Axis::X, start, end)}, {nu, DiffusionBoundary::velocity(flow, Axis::Y, start, end)}, {nu, DiffusionBoundary::velocity(flow, Axis::Z, start, end)}}} {}

        template <typename Read, typename Write>
        void accumulate(Read src, Write dst, float dt, float time, cuda::stream_ref stream) const
            requires (!implicit)
        {
            const auto pass = [&]<Axis axis>() {
                const auto old  = Channel<axis, Read>::select(src);
                const auto next = Channel<axis, Write>::select(dst);
                ControlVolume<typename decltype(old)::Lattice>::template launch<typename Operator::Accumulate>(stream, old, next, components[int(axis)], dt, time);
            };
            pass.template operator()<Axis::X>();
            pass.template operator()<Axis::Y>();
            pass.template operator()<Axis::Z>();
        }

        template <typename Vector>
        static constexpr std::size_t byte_count() {
            if constexpr (Vector::is_packed) return Operator::template Workspace<typename Vector::Packed>::required_bytes(false);
            else return std::max({Operator::template Workspace<typename Vector::X>::required_bytes(false), Operator::template Workspace<typename Vector::Y>::required_bytes(false), Operator::template Workspace<typename Vector::Z>::required_bytes(false)});
        }

        template <typename Read, typename Write, typename Iterations>
        void apply(Read src, Write dst, float dt, std::byte* scratch, cuda::stream_ref stream, Iterations budget, Report* reports, float from, float to) const {
            const auto pass = [&]<Axis axis>() {
                Report* report = nullptr;
                if constexpr (implicit) report = reports + int(axis);
                components[int(axis)].apply(Channel<axis, Read>::select(src), Channel<axis, Write>::select(dst), dt, scratch, stream, budget, report, from, to, nullptr);
            };
            pass.template operator()<Axis::X>();
            pass.template operator()<Axis::Y>();
            pass.template operator()<Axis::Z>();
        }
    };
}
#endif
