#ifndef PYRO_SOLVER_FLUID_SOURCE_CUH
#define PYRO_SOLVER_FLUID_SOURCE_CUH
#include "solver/core/block.cuh"
#include "solver/grid/boundary.cuh"
#include "solver/grid/types.cuh"
#include "solver/numerics/transfer.cuh"
#include "source_region.cuh"
#include "types.cuh"
#include <cmath>
#include <concepts>
#include <cuda/launch>
#include <cuda/stream>
#include <numbers>
#include <type_traits>

namespace pyro {
    namespace detail {
        template <typename Write, typename... Terms>
        __global__ void update_scalar(Block3D::Config config, Write field, IndexBox region, float dt, Terms... terms) {
            int3 index;
            if (!source_index(config, region, index)) return;
            float value       = field.load(index);
            const auto update = [&](const auto& term) {
                if constexpr (std::same_as<std::remove_cvref_t<decltype(term)>, float>) value *= term;
                else value = term.template apply<typename Write::Lattice>(index, value, dt);
            };
            (update(terms), ...);
            field.store(index, value);
        }
    }

    template <ScalarSourceMode mode, typename Input, typename Mask>
    struct ScalarSource {
        Input value;
        Mask mask  = 1.f;
        float rate = 1.f;

        template <typename Lattice>
        __device__ float derivative(int3 index, float q) const
            requires (mode == ScalarSourceMode::Add || mode == ScalarSourceMode::Relax || mode == ScalarSourceMode::Multiply)
        {
            const float w = detail::source_value<Lattice>(mask, index);
            const float s = detail::source_value<Lattice>(value, index);
            if constexpr (mode == ScalarSourceMode::Add) return w * s;
            if constexpr (mode == ScalarSourceMode::Relax) return rate * w * (s - q);
            else return w * s * q;
        }

        template <typename Lattice>
        __device__ float apply(int3 index, float q, float dt) const {
            const float w = detail::source_value<Lattice>(mask, index);
            if (w == 0.f) return q;
            const float s = detail::source_value<Lattice>(value, index);
            if constexpr (mode == ScalarSourceMode::Add) return fmaf(dt * w, s, q);
            if constexpr (mode == ScalarSourceMode::Replace) return w == 1.f ? s : fmaf(w, s - q, q);
            if constexpr (mode == ScalarSourceMode::Maximum) return fmaf(w, fmaxf(q, s) - q, q);
            if constexpr (mode == ScalarSourceMode::Minimum) return fmaf(w, fminf(q, s) - q, q);
            if constexpr (mode == ScalarSourceMode::Relax) return fmaf(-expm1f(-rate * w * dt), s - q, q);
            if constexpr (mode == ScalarSourceMode::Multiply) return q * expf(w * s * dt);
        }
    };

    template <VelocitySourceMode mode, typename Input, typename Mask>
    struct VelocitySource {
        Input value;
        Mask mask  = 1.f;
        float rate = 1.f;

        template <Axis axis>
        static constexpr bool acts_on = true;

        template <typename Read>
        struct Rate {
            VelocitySource drive;
            Read previous;

            template <Axis axis>
            static constexpr bool acts_on = true;

            template <typename Lattice, Axis axis>
            __device__ float apply(int3 index, float u, float dt) const {
                const float old = [&] {
                    if constexpr (!Read::FieldType::is_packed) return FieldAxis<Lattice, axis>::component(previous).load(index);
                    else {
                        const auto v = previous.load(index);
                        return FieldAxis<Lattice, axis>::component(v);
                    }
                }();
                const float w = detail::source_value<Lattice>(drive.mask, index);
                if (w == 0.f) return u;
                return fmaf(dt * drive.rate * w, drive.template target<Lattice, axis>(index) - old, u);
            }
        };

        template <typename Read>
        auto derivative(Read v) const
            requires (mode == VelocitySourceMode::Target)
        {
            return Rate<Read>{*this, v};
        }

        template <typename Lattice, Axis axis>
        __device__ float apply(int3 index, float u, float dt) const {
            const float w = detail::source_value<Lattice>(mask, index);
            if (w == 0.f) return u;
            const float desired = target<Lattice, axis>(index);
            if constexpr (mode == VelocitySourceMode::Acceleration) return fmaf(dt * w, desired, u);
            if constexpr (mode == VelocitySourceMode::Target) return fmaf(-expm1f(-rate * w * dt), desired - u, u);
            if constexpr (mode == VelocitySourceMode::Set) return w == 1.f ? desired : fmaf(w, desired - u, u);
        }

    private:
        template <typename Lattice, Axis axis>
        __device__ float target(int3 index) const {
            if constexpr (std::same_as<std::remove_cv_t<Input>, float3>) return FieldAxis<Lattice, axis>::component(value);
            else if constexpr (requires { typename Input::FieldType; }) {
                static_assert(std::same_as<typename Lattice::Domain, typename Input::FieldType::Domain>);
                if constexpr (!Input::FieldType::is_packed) return detail::source_value<Lattice>(FieldAxis<Lattice, axis>::component(value), index);
                else {
                    Boundary<float3> boundary{};
                    constexpr auto clamp = Extension::Clamp;
                    boundary.extension   = {clamp, clamp, clamp, clamp, clamp, clamp};
                    return Transfer<2>::template component<axis, Lattice::location>(value, index, boundary, BoundaryValues<float3>{});
                }
            } else {
                const auto v = value(Lattice::Domain::template index_to_world<Lattice::location>(index));
                return FieldAxis<Lattice, axis>::component(v);
            }
        }
    };

    struct Dissipation {
        float rate;

        static constexpr Dissipation half_life(float seconds) { return {std::numbers::ln2_v<float> / seconds}; }

        template <typename Lattice>
        __device__ float derivative(int3, float q) const {
            return -rate * q;
        }

        float factor(float dt) const { return std::exp(-rate * dt); }
    };

    struct ContinuousSource {
        template <typename Read, typename Write, typename... Terms>
        __device__ static void run(int3 p, Read src, Write dst, float dt, float stage_time, Terms... terms) {
            const float q       = src.load(p);
            const auto evaluate = [&](const auto& term) {
                if constexpr (requires { term.spatial_rate(src, p, stage_time); }) return term.spatial_rate(src, p, stage_time);
                else return term.template derivative<typename Read::Lattice>(p, q);
            };
            const float rate = (evaluate(terms) + ...);
            dst.store(p, fmaf(dt, rate, dst.load(p)));
        }
    };

    struct ScalarUpdate {
        template <typename Write, typename... Terms>
            requires (sizeof...(Terms) > 0 && Write::Lattice::location == Location::Cell && std::same_as<typename Write::FieldType::Value, float>)
        static void apply(Write field, float dt, cuda::stream_ref stream, const Terms&... terms) {
            const auto box = detail::source_region<typename Write::Lattice>(terms...);
            const auto n   = box.extent;
            if (n.x <= 0 || n.y <= 0 || n.z <= 0) return;
            const auto prepare = [dt](const auto& term) {
                if constexpr (requires { term.factor(dt); }) return term.factor(dt);
                else return term;
            };
            cuda::launch(stream, Block3D::config(n), detail::update_scalar<Write, decltype(prepare(terms))...>, field, box, dt, prepare(terms)...);
        }
    };
}
#endif
