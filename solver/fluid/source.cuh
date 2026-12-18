#ifndef PYRO_SOLVER_FLUID_SOURCE_CUH
#define PYRO_SOLVER_FLUID_SOURCE_CUH
#include "solver/core/block.cuh"
#include "solver/grid/types.cuh"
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

    template <SourceMode mode, typename Mask, typename Input>
    struct ScalarSource {
        Mask mask;
        Input value;
        float rate = 1.f;

        template <typename Lattice>
        __device__ float derivative(int3 index, float q) const
            requires (mode == SourceMode::Add || mode == SourceMode::Relax || mode == SourceMode::Multiply)
        {
            const float w = detail::source_value<Lattice>(mask, index);
            const float s = detail::source_value<Lattice>(value, index);
            if constexpr (mode == SourceMode::Add) return w * s;
            if constexpr (mode == SourceMode::Relax) return rate * w * (s - q);
            else return w * s * q;
        }

        template <typename Lattice>
        __device__ float apply(int3 index, float q, float dt) const {
            const float w = detail::source_value<Lattice>(mask, index);
            if (w == 0.f) return q;
            const float s = detail::source_value<Lattice>(value, index);
            if constexpr (mode == SourceMode::Add) return fmaf(dt * w, s, q);
            if constexpr (mode == SourceMode::Replace) return w == 1.f ? s : fmaf(w, s - q, q);
            if constexpr (mode == SourceMode::Maximum) return fmaf(w, fmaxf(q, s) - q, q);
            if constexpr (mode == SourceMode::Minimum) return fmaf(w, fminf(q, s) - q, q);
            if constexpr (mode == SourceMode::Relax) return fmaf(-expm1f(-rate * w * dt), s - q, q);
            if constexpr (mode == SourceMode::Multiply) return q * expf(w * s * dt);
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
