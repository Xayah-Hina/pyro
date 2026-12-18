#include "boundary.cuh"
#include "types.cuh"
#include <cuda/std/bit>

namespace pyro {
    template <typename T>
    unsigned Boundary<T>::constraint_mask(Axis axis, const BoundaryValues<T>& values, T& low, T& high) const {
        unsigned mask = 0;
        auto lo       = cuda::std::bit_cast<cuda::std::array<float, channels>>(values.at(axis, Side::Low));
        auto hi       = cuda::std::bit_cast<cuda::std::array<float, channels>>(values.at(axis, Side::High));
        for (int c = 0; c < channels; ++c) {
            const auto lower = conditions[c].at(axis, Side::Low);
            const auto upper = conditions[c].at(axis, Side::High);
            if (lower.prescribed()) {
                mask |= 1u << c;
                if (lower.kind == Condition::Robin) lo[c] /= lower.a;
            }
            if (upper.prescribed()) {
                mask |= 1u << (channels + c);
                if (upper.kind == Condition::Robin) hi[c] /= upper.a;
            }
        }
        low  = cuda::std::bit_cast<T>(lo);
        high = cuda::std::bit_cast<T>(hi);
        return mask;
    }

    template <typename T>
    bool Boundary<T>::reflection(Axis axis, Side side, bool on_grid, float distance, const BoundaryValues<T>& values, cuda::std::array<Affine, channels>& maps) const {
        const auto mode = extension.at(axis, side);
        if (mode != Extension::Constrained && mode != Extension::Even && mode != Extension::Odd) return false;
        const auto data = cuda::std::bit_cast<cuda::std::array<float, channels>>(values.at(axis, side));
        for (int c = 0; c < channels; ++c) {
            if (mode == Extension::Constrained) {
                const auto rule = conditions[c].at(axis, side);
                if (on_grid && rule.kind == Condition::Robin && rule.b != 0.f) return false;
                maps[c] = rule.affine(distance, data[c]);
            } else maps[c] = {mode == Extension::Even ? 1.f : -1.f, 0.f};
        }
        return true;
    }

    template struct Boundary<float>;
    template struct Boundary<float2>;
    template struct Boundary<float3>;
    template struct Boundary<float4>;
}
