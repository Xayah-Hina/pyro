#ifndef PYRO_FLUID_BUOYANCY_CUH
#define PYRO_FLUID_BUOYANCY_CUH
#include "force.cuh"
#include "state.cuh"
#include <cstddef>

namespace pyro {
    enum struct BuoyancyMode : unsigned char { Temperature, Smoke, Combined };

    template <BuoyancyMode mode, ForceDirection direction, int order>
        requires (order == 2 || order == 4)
    struct Buoyancy {
        float heat_lift, smoke_weight;
        float3 up{0.f, 1.f, 0.f};

        template <typename Smoke, typename Heat>
        struct Sample {
            Smoke smoke;
            Heat temperature;
            float heat_lift, smoke_weight;
            float3 up;

            template <Axis axis>
            static constexpr bool acts_on = direction == ForceDirection::Vector || static_cast<int>(axis) == static_cast<int>(direction);

            template <typename Lattice, Axis axis>
            __device__ float apply(int3 index, float u, float dt) const {
                float a = 0.f;
                if constexpr (mode != BuoyancyMode::Smoke) a = heat_lift * detail::source_value<Lattice, order>(temperature, index);
                if constexpr (mode != BuoyancyMode::Temperature) a = fmaf(-smoke_weight, detail::source_value<Lattice, order>(smoke, index), a);
                if constexpr (direction == ForceDirection::Vector) a *= FieldAxis<Lattice, axis>::component(up);
                return fmaf(dt, a, u);
            }
        };

        template <typename Smoke, typename Heat>
        auto bind(const Smoke& smoke, const Heat& temperature) const&
            requires (mode == BuoyancyMode::Combined)
        {
            return [this, &smoke, &temperature](int current, int stage) {
                auto s = detail::transport_input(smoke, current, stage);
                auto t = detail::transport_input(temperature, current, stage);
                static_assert(decltype(s)::Lattice::location == Location::Cell && decltype(t)::Lattice::location == Location::Cell);
                return Sample<decltype(s), decltype(t)>{s, t, heat_lift, smoke_weight, up};
            };
        }

        template <typename Slots>
        auto bind(const Slots& fields) const&
            requires (mode != BuoyancyMode::Combined)
        {
            return [this, &fields](int current, int stage) {
                auto field = detail::transport_input(fields, current, stage);
                static_assert(decltype(field)::Lattice::location == Location::Cell);
                if constexpr (mode == BuoyancyMode::Temperature) return Sample<std::nullptr_t, decltype(field)>{nullptr, field, heat_lift, smoke_weight, up};
                else return Sample<decltype(field), std::nullptr_t>{field, nullptr, heat_lift, smoke_weight, up};
            };
        }
    };
}
#endif
