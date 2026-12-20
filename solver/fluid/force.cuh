#ifndef PYRO_SOLVER_FLUID_FORCE_CUH
#define PYRO_SOLVER_FLUID_FORCE_CUH
#include "solver/core/block.cuh"
#include "solver/core/memory.cuh"
#include "solver/grid/field.cuh"
#include "solver/grid/grid.cuh"
#include "solver/grid/types.cuh"
#include "solver/numerics/difference.cuh"
#include "solver/numerics/transfer.cuh"
#include "source.cuh"
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cuda/launch>
#include <cuda/stream>
#include <optional>
#include <type_traits>

namespace pyro {
    enum struct ForceDirection : unsigned char { X, Y, Z, Vector };
    enum struct BuoyancyMode : unsigned char { Temperature, Smoke, Combined };

    namespace detail {
        template <Axis axis, typename Write, typename... Terms>
        __global__ void apply_forces(Block3D::Config config, Write target, IndexBox box, float dt, Terms... terms) {
            int3 index;
            if (!source_index(config, box, index)) return;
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
                cuda::launch(stream, Block3D::config(n), detail::apply_forces<axis, View, Terms...>, field, box, dt, terms...);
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

    template <BuoyancyMode mode, ForceDirection direction>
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
                if constexpr (mode != BuoyancyMode::Smoke) a = heat_lift * detail::source_value<Lattice>(temperature, index);
                if constexpr (mode != BuoyancyMode::Temperature) a = fmaf(-smoke_weight, detail::source_value<Lattice>(smoke, index), a);
                if constexpr (direction == ForceDirection::Vector) a *= FieldAxis<Lattice, axis>::component(up);
                return fmaf(dt, a, u);
            }
        };

        template <typename Smoke, typename Heat>
        auto bind(Smoke smoke, Heat temperature) const
            requires (mode == BuoyancyMode::Combined)
        {
            static_assert(Smoke::Lattice::location == Location::Cell && Heat::Lattice::location == Location::Cell);
            return Sample<Smoke, Heat>{smoke, temperature, heat_lift, smoke_weight, up};
        }

        template <typename Scalar>
        auto bind(Scalar field) const
            requires (mode != BuoyancyMode::Combined)
        {
            static_assert(Scalar::Lattice::location == Location::Cell);
            if constexpr (mode == BuoyancyMode::Temperature) return Sample<std::nullptr_t, Scalar>{nullptr, field, heat_lift, smoke_weight, up};
            else return Sample<Scalar, std::nullptr_t>{field, nullptr, heat_lift, smoke_weight, up};
        }
    };

    enum struct VorticityStorage : unsigned char { Cached, Recomputed };

    namespace detail {
        template <VorticityStorage storage, typename Carrier>
        struct ConfinementField {
            static constexpr bool cached = storage == VorticityStorage::Cached;
            using Cell                   = Field<typename Carrier::FieldType::Domain, std::conditional_t<cached, FP32x4, FP32>, Location::Cell, Storage::Linear, NoGhost>;

            Carrier velocity;
            typename Cell::WriteView data;
            float strength, epsilon;

            template <Axis axis>
            static constexpr bool acts_on = true;

            template <Axis axis>
            __device__ static int3 cell(int3 p) {
                int& i = FieldAxis<Cell, axis>::component(p);
                i      = min(max(i, 0), FieldAxis<Cell, axis>::length - 1);
                return p;
            }

            __device__ float3 curl(int3 index) const {
                const auto slope = [&]<Axis axis, Axis component>() {
                    return Difference<2>::template first<Placement::Collocated, false>(
                        [&](int delta) {
                            int3 p = index;
                            FieldAxis<Cell, axis>::component(p) += delta;
                            const int3 q = cell<axis>(p);
                            if constexpr (Carrier::FieldType::vector_layout == VectorLayout::Cell) {
                                const auto v = velocity.load(q);
                                return FieldAxis<Cell, component>::component(v);
                            } else return Transfer<2>::template component<component, Location::Cell>(velocity, q);
                        },
                        1.f / FieldAxis<Cell, axis>::spacing);
                };
                return {slope.template operator()<Axis::Y, Axis::Z>() - slope.template operator()<Axis::Z, Axis::Y>(), slope.template operator()<Axis::Z, Axis::X>() - slope.template operator()<Axis::X, Axis::Z>(), slope.template operator()<Axis::X, Axis::Y>() - slope.template operator()<Axis::Y, Axis::X>()};
            }

            __device__ float3 acceleration(int3 index) const {
                const auto derivative = [&]<Axis axis>() {
                    return Difference<2>::template first<Placement::Collocated, false>(
                        [&](int delta) {
                            int3 p = index;
                            FieldAxis<Cell, axis>::component(p) += delta;
                            if constexpr (cached) return data.load(cell<axis>(p)).w;
                            else return data.load(cell<axis>(p));
                        },
                        1.f / FieldAxis<Cell, axis>::spacing);
                };
                const float x     = derivative.template operator()<Axis::X>();
                const float y     = derivative.template operator()<Axis::Y>();
                const float z     = derivative.template operator()<Axis::Z>();
                const float scale = strength / (sqrtf(x * x + y * y + z * z) + epsilon);
                const auto w      = [&] {
                    if constexpr (cached) {
                        const auto v = data.load(index);
                        return float3{v.x, v.y, v.z};
                    } else return curl(index);
                }();
                return {scale * (y * w.z - z * w.y), scale * (z * w.x - x * w.z), scale * (x * w.y - y * w.x)};
            }

            template <typename Lattice, Axis axis>
            __device__ float apply(int3 index, float u, float dt) const {
                const float a = Transfer<2>::template stencil<Location::Cell, Lattice::location>(index, [&](int3 p) {
                    const auto value = acceleration(cell<axis>(p));
                    return FieldAxis<Cell, axis>::component(value);
                });
                return fmaf(dt, a, u);
            }
        };

        template <typename FieldType>
        __global__ void compute_vorticity(Block3D::Config config, FieldType field) {
            int3 index;
            if (!source_index(config, FieldType::Cell::active_box, index)) return;
            const auto w          = field.curl(index);
            const float magnitude = sqrtf(w.x * w.x + w.y * w.y + w.z * w.z);
            if constexpr (FieldType::cached) field.data.store(index, {w.x, w.y, w.z, magnitude});
            else field.data.store(index, magnitude);
        }
    }

    template <VorticityStorage storage>
    struct Confinement {
        float strength;
        float epsilon = 1.e-6f;
        std::optional<float> reference_length{};

        template <typename Carrier>
        struct Workspace {
            using Cell                              = typename detail::ConfinementField<storage, Carrier>::Cell;
            static constexpr std::size_t alignment  = alignof(typename Cell::Format::Element);
            static constexpr std::size_t byte_count = Cell::Memory::byte_count;
        };

        template <typename Carrier>
        auto prepare(Carrier velocity, std::byte* workspace, cuda::stream_ref stream) const {
            constexpr auto config = Block3D::config(Carrier::FieldType::Domain::resolution);
            const float h         = reference_length.value_or(Carrier::FieldType::Domain::isotropic ? Carrier::FieldType::Domain::spacing.x : std::cbrt(Carrier::FieldType::Domain::cell_volume));
            detail::ConfinementField<storage, Carrier> sample{velocity, {{reinterpret_cast<typename detail::ConfinementField<storage, Carrier>::Cell::Format::Element*>(workspace)}}, strength * h, epsilon};
            cuda::launch(stream, config, detail::compute_vorticity<decltype(sample)>, sample);
            return sample;
        }
    };
}
#endif
