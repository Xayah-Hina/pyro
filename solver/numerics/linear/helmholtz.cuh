#ifndef PYRO_SOLVER_NUMERICS_LINEAR_HELMHOLTZ_CUH
#define PYRO_SOLVER_NUMERICS_LINEAR_HELMHOLTZ_CUH
#include "solver/grid/boundary.cuh"
#include "solver/grid/control_volume.cuh"
#include "solver/grid/field.cuh"
#include "solver/grid/grid.cuh"
#include "solver/grid/types.cuh"
#include <algorithm>
#include <cstddef>
#include <type_traits>

namespace pyro {
    template <typename Lattice>
    struct Helmholtz {
        using Domain = typename Lattice::Domain;
        using Volume = ControlVolume<Lattice>;

        static constexpr auto site = Lattice::location;
        template <typename T, int threads, unsigned limit>
        using Nullspace = void;
        using Vector    = typename Volume::Scalar;
        __device__ bool prescribed(int3 p) const { return row<std::nullptr_t, true>(nullptr, p, {}).fixed; }

        BoundaryConditions boundary{};
        float tau{};

        struct Row {
            float stiffness{}, diagonal{}, load{};
            bool fixed{};
        };

        template <typename Read, bool homogeneous>
        __device__ Row row(Read field, int3 p, BoundaryValues<float> values) const {
            constexpr bool diagonal_only = std::is_null_pointer_v<Read>;
            const float center           = [&] {
                if constexpr (diagonal_only) return 0.f;
                else return field.load(p);
            }();
            const float volume = Volume::weight(p);
            Row result{};

            const auto direction = [&]<Axis axis>() {
                using Geometry      = FieldAxis<Lattice, axis>;
                constexpr float inv = 1.f / Geometry::spacing;
                const float area    = volume / Volume::template fraction<axis>(p);
                const float factor  = area * inv * inv;
                const int i         = Geometry::component(p);
                const auto visit    = [&](int d, Side side) {
                    const int j = i + d;
                    if (j < 0 || j >= Geometry::count) {
                        const auto rule   = boundary.at(axis, side);
                        const float value = homogeneous ? 0.f : values.at(axis, side);
                        if constexpr (Geometry::on_grid) {
                            if (rule.prescribed()) {
                                result.fixed = true;
                                result.load  = rule.kind == Condition::Robin ? value / rule.a : value;
                                return;
                            }
                            const float a = rule.kind == Condition::Robin ? rule.a / rule.b : 0.f;
                            const float b = rule.kind == Condition::Robin ? value / rule.b : value;
                            result.diagonal += area * inv * a;
                            result.stiffness += area * inv * a * center;
                            result.load += area * inv * b;
                        } else {
                            const auto ghost = rule.affine(.5f * Geometry::spacing, value);
                            result.diagonal += factor * (1.f - ghost.scale);
                            result.stiffness += factor * (1.f - ghost.scale) * center;
                            result.load += factor * ghost.bias;
                        }
                        return;
                    }

                    if constexpr (Geometry::on_grid)
                        if (j == 0 || j == Geometry::length) {
                            const auto rule = boundary.at(axis, side);
                            if (rule.prescribed()) {
                                result.diagonal += factor;
                                result.stiffness += factor * center;
                                if constexpr (!homogeneous) result.load += factor * values.at(axis, side) / (rule.kind == Condition::Robin ? rule.a : 1.f);
                                return;
                            }
                        }
                    result.diagonal += factor;
                    if constexpr (!diagonal_only) result.stiffness += factor * (center - field.load(Volume::template shift<axis>(p, d)));
                };
                visit(-1, Side::Low);
                if (!result.fixed) visit(1, Side::High);
            };

            direction.template operator()<Axis::X>();
            if (!result.fixed) direction.template operator()<Axis::Y>();
            if (!result.fixed) direction.template operator()<Axis::Z>();
            return result;
        }

        template <typename Read>
        __device__ float apply(Read field, int3 p) const {
            const auto r = row<Read, true>(field, p, {});
            return r.fixed ? field.load(p) : fmaf(tau, r.stiffness, Volume::weight(p) * field.load(p));
        }

        __device__ float diagonal(int3 p) const {
            const auto r = row<std::nullptr_t, true>(nullptr, p, {});
            return r.fixed ? 1.f : fmaf(tau, r.diagonal, Volume::weight(p));
        }

        template <typename Read, typename Rhs>
        __device__ float residual(Read x, Rhs rhs, int3 p) const {
            return rhs.load(p) - apply(x, p);
        }

        float explicit_rate(float coefficient) const {
            const auto bound = [&]<Axis axis>() -> float {
                using Geometry         = FieldAxis<Lattice, axis>;
                constexpr float factor = 1.f / (Geometry::spacing * Geometry::spacing);
                float max_row          = 2.f;
                for (Side side : {Side::Low, Side::High}) {
                    const auto rule = boundary.at(axis, side);
                    if constexpr (!Geometry::on_grid) {
                        const float scale = rule.affine(.5f * Geometry::spacing, 0.f).scale;
                        if constexpr (Geometry::count == 1) max_row -= scale;
                        else max_row = std::max(max_row, 2.f - scale);
                    } else if (rule.kind == Condition::Robin && !rule.prescribed()) max_row = std::max(max_row, 2.f * (1.f + Geometry::spacing * rule.a / rule.b));
                }
                return factor * max_row;
            };
            return coefficient * (bound.template operator()<Axis::X>() + bound.template operator()<Axis::Y>() + bound.template operator()<Axis::Z>());
        }
    };
}
#endif
