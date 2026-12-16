#ifndef PYRO_FLUID_FORCE_CUH
#define PYRO_FLUID_FORCE_CUH
#include "source.cuh"
#include <concepts>
#include <cuda/stream>
#include <type_traits>

namespace pyro {
    enum struct VelocityMode : unsigned char { Acceleration, Target, Set };
    enum struct ForceDirection : unsigned char { X, Y, Z, Vector };

    template <VelocityMode mode, typename Input, typename Mask>
    struct VelocitySource {
        static constexpr bool finite_update = mode != VelocityMode::Acceleration;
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
                const float w = detail::source_value<Lattice, 2>(drive.mask, index);
                if (w == 0.f) return u;
                return fmaf(dt * drive.rate * w, drive.template target<Lattice, axis>(index) - old, u);
            }
        };

        template <typename Read>
        auto derivative(Read v) const
            requires (mode == VelocityMode::Target)
        {
            return Rate<Read>{*this, v};
        }

        template <typename Lattice, Axis axis>
        __device__ float apply(int3 index, float u, float dt) const {
            const float w = detail::source_value<Lattice, 2>(mask, index);
            if (w == 0.f) return u;
            const float desired = target<Lattice, axis>(index);
            if constexpr (mode == VelocityMode::Acceleration) return fmaf(dt * w, desired, u);
            if constexpr (mode == VelocityMode::Target) return fmaf(-expm1f(-rate * w * dt), desired - u, u);
            if constexpr (mode == VelocityMode::Set) return w == 1.f ? desired : fmaf(w, desired - u, u);
        }

    private:
        template <typename Lattice, Axis axis>
        __device__ float target(int3 index) const {
            using Direction = FieldAxis<Lattice, axis>;
            if constexpr (std::same_as<std::remove_cv_t<Input>, float3>) return Direction::component(value);
            else if constexpr (requires { typename Input::FieldType; }) {
                static_assert(std::same_as<typename Lattice::Domain, typename Input::FieldType::Domain> && Input::FieldType::periodic == Lattice::periodic);
                if constexpr (!Input::FieldType::is_packed) return detail::source_value<Lattice, 2>(Direction::component(value), index);
                else {
                    Boundary<float3> boundary{};
                    constexpr auto clamp = Extension::Clamp;
                    boundary.extension   = {clamp, clamp, clamp, clamp, clamp, clamp};
                    return Transfer<2>::template component<axis, Lattice::location>(value, index, boundary, BoundaryValues<float3>{});
                }
            } else {
                const auto v = value(Lattice::Domain::template index_to_world<Lattice::location>(index));
                return Direction::component(v);
            }
        }
    };

    namespace detail {
        template <typename Term>
        inline constexpr bool stage_force = [] {
            if constexpr (requires { Term::finite_update; }) return !Term::finite_update;
            else return true;
        }();

        template <Axis axis, typename Write, typename... Terms>
        __global__ void apply_forces(Write target, IndexBox box, float dt, Terms... terms) {
            int3 index;
            if (!source_index(box, index)) return;
            auto v            = target.load(index);
            const auto update = [&]<typename Term>(const Term& term) {
                const auto component = [&]<Axis a>(float& value) {
                    if constexpr (Term::template acts_on<a>) value = term.template apply<typename Write::Lattice, a>(index, value, dt);
                };
                if constexpr (std::same_as<decltype(v), float3>) {
                    if constexpr (requires { term.acceleration(index); }) {
                        const auto a = term.acceleration(index);
                        v            = {fmaf(dt, a.x, v.x), fmaf(dt, a.y, v.y), fmaf(dt, a.z, v.z)};
                    } else {
                        component.template operator()<Axis::X>(v.x);
                        component.template operator()<Axis::Y>(v.y);
                        component.template operator()<Axis::Z>(v.z);
                    }
                } else component.template operator()<axis>(v);
            };
            (update(terms), ...);
            target.store(index, v);
        }
    }

    struct Force {
        template <typename Write, typename... Terms>
            requires (sizeof...(Terms) > 0 && (Write::FieldType::vector_layout == VectorLayout::MAC || Write::FieldType::vector_layout == VectorLayout::Cell))
        static void apply(Write target, float dt, cuda::stream_ref stream, const Terms&... terms) {
            const auto launch = [&]<Axis axis, typename View>(View field) {
                const auto box = detail::source_region<typename View::Lattice>(terms...);
                const auto n   = box.extent;
                if (n.x <= 0 || n.y <= 0 || n.z <= 0) return;
                constexpr auto b  = Block3D<32, 4, 2>::threads;
                const auto blocks = Block3D<32, 4, 2>::blocks(n);
                detail::apply_forces<axis><<<blocks, b, 0, stream.get()>>>(field, box, dt, terms...);
            };
            constexpr bool x = (Terms::template acts_on<Axis::X> || ...);
            constexpr bool y = (Terms::template acts_on<Axis::Y> || ...);
            constexpr bool z = (Terms::template acts_on<Axis::Z> || ...);
            if constexpr (Write::FieldType::collocated && (x + y + z > 1 || Write::FieldType::is_packed)) launch.template operator()<Axis::X>(target);
            else {
                if constexpr (x) launch.template operator()<Axis::X>(target.x);
                if constexpr (y) launch.template operator()<Axis::Y>(target.y);
                if constexpr (z) launch.template operator()<Axis::Z>(target.z);
            }
        }
    };
}
#endif
