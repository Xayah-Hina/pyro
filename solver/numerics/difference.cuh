#ifndef PYRO_SOLVER_NUMERICS_DIFFERENCE_CUH
#define PYRO_SOLVER_NUMERICS_DIFFERENCE_CUH
#include "solver/grid/grid.cuh"
#include "solver/grid/types.cuh"
#include <cuda/std/array>
#include <cuda/std/bit>

namespace pyro {
    enum struct Placement : unsigned char { Collocated, Staggered };

    template <int accuracy>
        requires (accuracy == 2 || accuracy == 4)
    struct Difference {
        static constexpr int radius          = accuracy / 2;
        static constexpr int div_grad_radius = accuracy - 1;

        static constexpr Location destination(Location source, Axis axis, Placement placement) {
            const int mask = placement == Placement::Staggered ? 1 << static_cast<int>(axis) : 0;
            return static_cast<Location>(static_cast<int>(source) ^ mask);
        }

        template <Placement placement, bool on_grid>
        static constexpr int lower = radius - (placement == Placement::Staggered && on_grid);

        template <Placement placement, bool on_grid>
        static constexpr int upper = radius - (placement == Placement::Staggered && !on_grid);

        template <Placement placement, bool on_grid, typename Read>
        __device__ static auto first(const Read& read, float inverse_spacing) {
            constexpr int channels   = sizeof(read(0)) / sizeof(float);
            constexpr int lo         = -lower<placement, on_grid> + radius - 1;
            constexpr int hi         = upper<placement, on_grid> - radius + 1;
            constexpr bool staggered = placement == Placement::Staggered;
            const auto left          = cuda::std::bit_cast<cuda::std::array<float, channels>>(read(lo));
            const auto right         = cuda::std::bit_cast<cuda::std::array<float, channels>>(read(hi));
            cuda::std::array<float, channels> result;
            if constexpr (accuracy == 2) {
                const float scale = (staggered ? 1.f : .5f) * inverse_spacing;
#pragma unroll
                for (int c = 0; c < channels; ++c) result[c] = (right[c] - left[c]) * scale;
            } else {
                const auto far_left  = cuda::std::bit_cast<cuda::std::array<float, channels>>(read(lo - 1));
                const auto far_right = cuda::std::bit_cast<cuda::std::array<float, channels>>(read(hi + 1));
                const float scale    = inverse_spacing / (staggered ? 24.f : 12.f);
#pragma unroll
                for (int c = 0; c < channels; ++c) result[c] = ((staggered ? 27.f : 8.f) * (right[c] - left[c]) - (far_right[c] - far_left[c])) * scale;
            }
            return cuda::std::bit_cast<decltype(read(0))>(result);
        }

        template <bool composed, typename Read>
        __device__ static auto second(const Read& read, float inverse_spacing) {
            constexpr int channels = sizeof(read(0)) / sizeof(float);
            const float scale      = inverse_spacing * inverse_spacing;
            const auto center      = cuda::std::bit_cast<cuda::std::array<float, channels>>(read(0));
            const auto pair        = [&](int distance) {
                const auto left  = cuda::std::bit_cast<cuda::std::array<float, channels>>(read(-distance));
                const auto right = cuda::std::bit_cast<cuda::std::array<float, channels>>(read(distance));
                cuda::std::array<float, channels> delta;
#pragma unroll
                for (int c = 0; c < channels; ++c) delta[c] = (left[c] - center[c]) + (right[c] - center[c]);
                return delta;
            };
            const auto one = pair(1);
            cuda::std::array<float, channels> result;
            if constexpr (accuracy == 2) {
#pragma unroll
                for (int c = 0; c < channels; ++c) result[c] = one[c] * scale;
            } else if constexpr (composed) {
                const auto two   = pair(2);
                const auto three = pair(3);
#pragma unroll
                for (int c = 0; c < channels; ++c) result[c] = (783.f * one[c] - 54.f * two[c] + three[c]) * (scale / 576.f);
            } else {
                const auto two = pair(2);
#pragma unroll
                for (int c = 0; c < channels; ++c) result[c] = (16.f * one[c] - two[c]) * (scale / 12.f);
            }
            return cuda::std::bit_cast<decltype(read(0))>(result);
        }
    };
}
#endif
