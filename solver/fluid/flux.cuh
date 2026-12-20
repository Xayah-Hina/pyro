#ifndef PYRO_SOLVER_FLUID_FLUX_CUH
#define PYRO_SOLVER_FLUID_FLUX_CUH
#include "flow_boundary.cuh"
#include "integration.cuh"
#include "solver/grid/boundary.cuh"
#include "solver/grid/control_volume.cuh"
#include "solver/grid/field.cuh"
#include "solver/grid/grid.cuh"
#include "solver/grid/types.cuh"
#include "solver/grid/vector_field.cuh"
#include "solver/numerics/reconstruction.cuh"
#include "types.cuh"
#include <concepts>
#include <cstddef>
#include <cuda/cmath>
#include <cuda/std/limits>
#include <cuda/stream>
#include <cuda_runtime.h>
#include <type_traits>

namespace pyro {
    enum struct Convection : unsigned char { Conservative, Advective, Skew };
    enum struct FluxLimit : unsigned char { None, Positive, Bounded };
    enum struct FluxStorage : unsigned char { Recomputed, Stored };

    struct FluxBoundary {
        BoundaryValues<float> exterior{};
        unsigned walls{};

        template <typename Values>
        static FluxBoundary at(const Values& values, unsigned walls, float fraction) {
            if constexpr (std::same_as<Values, TransportValues<float>>) return {values.at(fraction), walls};
            else return {values, walls};
        }
    };

    template <typename Lattice, Axis axis>
    struct Interface {
        using Geometry              = FieldAxis<Lattice, axis>;
        static constexpr auto n     = ControlVolume<Lattice>::n;
        static constexpr auto shape = [] {
            auto dims = n;
            ++Geometry::component(dims);
            return dims;
        }();
        static constexpr std::size_t bytes = cuda::round_up(sizeof(float) * shape.x * shape.y * shape.z, 16);

        __device__ static int offset(int3 p) { return p.x + shape.x * (p.y + shape.y * p.z); }
        __device__ static int3 right(int3 p) { return ControlVolume<Lattice>::template shift<axis>(p, 1); }

        template <typename Faces>
        __device__ static float velocity(Faces faces, int3 p) {
            auto face = Geometry::component(faces);
            if constexpr (Lattice::location == Location::Cell) return face.load(p);
            else {
                constexpr Axis component = Lattice::location == Location::FaceX ? Axis::X : Lattice::location == Location::FaceY ? Axis::Y : Axis::Z;
                using ComponentAxis      = FieldAxis<typename decltype(face)::Lattice, component>;
                int3 q                   = p;
                int& a                   = ComponentAxis::component(p);
                int& b                   = ComponentAxis::component(q);
                a                        = min(a, ComponentAxis::count - 1);
                b                        = max(0, b - 1);
                return .5f * (face.load(p) + face.load(q));
            }
        }

        template <typename Faces>
        __device__ static float speed(Faces faces, int3 p, unsigned walls) {
            const int i = Geometry::component(p);
            if ((i == 0 || i == Geometry::count) && (walls & FlowFace::bit(axis, i ? Side::High : Side::Low))) return 0.f;
            return velocity(faces, p);
        }
    };

    template <Reconstruction scheme, Slope slope, FluxStorage storage, FluxLimit limit, Convection form>
        requires (limit == FluxLimit::None || form == Convection::Conservative)
    struct Flux {
        static constexpr auto limiting = limit;

        template <typename Lattice, Integration integrator = Integration::Euler>
        struct Workspace {
            static constexpr auto x                 = Interface<Lattice, Axis::X>::bytes;
            static constexpr auto y                 = Interface<Lattice, Axis::Y>::bytes;
            static constexpr auto z                 = Interface<Lattice, Axis::Z>::bytes;
            static constexpr std::size_t flux_bytes = storage == FluxStorage::Stored ? x + y + z : 0;
            static constexpr std::size_t alignment  = alignof(float2);
            static constexpr std::size_t temporary  = integrator == Integration::Euler ? 0 : ControlVolume<Lattice>::bytes;
            static constexpr std::size_t byte_count = temporary + flux_bytes + (limit == FluxLimit::None ? 0 : 2 * ControlVolume<Lattice>::bytes);

            std::byte* data;

            template <Axis axis>
            __device__ float& flux(int3 p) const {
                constexpr auto offset = axis == Axis::X ? 0 : axis == Axis::Y ? x : x + y;
                return reinterpret_cast<float*>(data + offset)[Interface<Lattice, axis>::offset(p)];
            }

            __device__ float2& ratio(int3 p) const { return reinterpret_cast<float2*>(data + flux_bytes)[p.x + ControlVolume<Lattice>::n.x * (p.y + ControlVolume<Lattice>::n.y * p.z)]; }
        };

        template <typename Read, typename Faces>
        struct Transport {
            using Lattice = typename Read::Lattice;
            using Volume  = ControlVolume<Lattice>;
            Read field;
            Faces faces;
            FluxBoundary bc;
            Workspace<Lattice> work;

            template <Axis axis>
            __device__ float sample(int3 p, int offset) const {
                int& i = FieldAxis<Lattice, axis>::component(p);
                i += offset;
                i = max(0, min(FieldAxis<Lattice, axis>::count - 1, i));
                return field.load(p);
            }

            template <Axis axis>
            __device__ float speed(int3 p) const {
                return Interface<Lattice, axis>::speed(faces, p, bc.walls);
            }

            template <Axis axis, bool low>
            __device__ float face(int3 p) const {
                const float u = speed<axis>(p);
                const int i   = FieldAxis<Lattice, axis>::component(p);
                if (i == 0) return u * (u > 0.f ? bc.exterior.at(axis, Side::Low) : sample<axis>(p, 0));
                if (i == FieldAxis<Lattice, axis>::count) return u * (u < 0.f ? bc.exterior.at(axis, Side::High) : sample<axis>(p, -1));
                const int up = u >= 0.f ? -1 : 0;
                if constexpr (low) return u * sample<axis>(p, up);
                else return u * ReconstructionScheme<scheme, slope>::at([&](int delta) { return sample<axis>(p, up + (u >= 0.f ? delta : -delta)); });
            }

            template <Axis axis>
            __device__ float high(int3 p) const {
                if constexpr (storage == FluxStorage::Stored) return work.template flux<axis>(p);
                else return face<axis, false>(p);
            }

            template <Axis axis>
            __device__ float limited(int3 p) const {
                const float hi = high<axis>(p);
                if constexpr (limit == FluxLimit::None) return hi;
                else {
                    const int i = FieldAxis<Lattice, axis>::component(p);
                    if (i == 0 || i == FieldAxis<Lattice, axis>::count) return hi;
                    const float lo     = face<axis, true>(p);
                    const float2 left  = work.ratio(Volume::template shift<axis>(p, -1));
                    const float2 right = work.ratio(p);
                    return fmaf(hi - lo, hi > lo ? fminf(left.y, right.x) : fminf(left.x, right.y), lo);
                }
            }

            __device__ float rate(int3 p) const {
                const auto derivative = [&]<Axis axis>() {
                    const int3 r = Interface<Lattice, axis>::right(p);
                    float delta  = limited<axis>(p) - limited<axis>(r);
                    if constexpr (form != Convection::Conservative) {
                        const float q    = field.load(p);
                        const float left = speed<axis>(p), right = speed<axis>(r);
                        float a = .5f * (sample<axis>(p, -1) - q);
                        float b = .5f * (q - sample<axis>(p, 1));
                        if (FieldAxis<Lattice, axis>::component(p) == 0 && left > 0.f) a = bc.exterior.at(axis, Side::Low) - q;
                        if (FieldAxis<Lattice, axis>::component(r) == FieldAxis<Lattice, axis>::count && right < 0.f) b = q - bc.exterior.at(axis, Side::High);
                        const float adv = left * a + right * b;
                        if constexpr (form == Convection::Advective) delta = adv;
                        else delta = .5f * (delta + adv);
                    }
                    return delta / (FieldAxis<Lattice, axis>::spacing * Volume::template fraction<axis>(p));
                };
                return derivative.template operator()<Axis::X>() + derivative.template operator()<Axis::Y>() + derivative.template operator()<Axis::Z>();
            }
        };

        struct Store {
            template <typename T>
            __device__ static void run(int3 p, T op) {
                const auto save = [&]<Axis axis>() {
                    op.work.template flux<axis>(p) = op.template face<axis, false>(p);
                    if (FieldAxis<typename T::Lattice, axis>::component(p) == FieldAxis<typename T::Lattice, axis>::count - 1) {
                        const auto q                   = Interface<typename T::Lattice, axis>::right(p);
                        op.work.template flux<axis>(q) = op.template face<axis, false>(q);
                    }
                };
                save.template operator()<Axis::X>();
                save.template operator()<Axis::Y>();
                save.template operator()<Axis::Z>();
            }
        };

        struct Ratios {
            template <typename T>
            __device__ static void run(int3 p, T op, float dt, float decay) {
                float value = op.field.load(p), lower = value, upper = value, positive = 0.f, negative = 0.f;
                if constexpr (limit == FluxLimit::Positive) value = fmaf(-dt * decay, value, value);
                const auto direction = [&]<Axis axis>() {
                    using Geometry    = FieldAxis<typename T::Lattice, axis>;
                    const float scale = dt / (Geometry::spacing * T::Volume::template fraction<axis>(p));
                    const auto add    = [&](int3 face, int shift, float factor) {
                        const float lo   = op.template face<axis, true>(face);
                        const float flux = factor * (op.template high<axis>(face) - lo);
                        value += factor * lo;
                        positive += fmaxf(flux, 0.f);
                        negative += fminf(flux, 0.f);
                        float neighbor = op.template sample<axis>(p, shift);
                        if (Geometry::component(face) == 0 || Geometry::component(face) == Geometry::count) {
                            if (factor * op.template speed<axis>(face) > 0.f) neighbor = op.bc.exterior.at(axis, shift < 0 ? Side::Low : Side::High);
                        }
                        lower = fminf(lower, neighbor);
                        upper = fmaxf(upper, neighbor);
                    };
                    add(p, -1, scale);
                    add(Interface<typename T::Lattice, axis>::right(p), 1, -scale);
                };
                direction.template operator()<Axis::X>();
                direction.template operator()<Axis::Y>();
                direction.template operator()<Axis::Z>();
                if constexpr (limit == FluxLimit::Positive) lower = 0.f;
                const auto ratio = [](float available, float requested) {
                    constexpr float reserve = 1.f - 16.f * cuda::std::numeric_limits<float>::epsilon();
                    const float capacity    = fmaf(available, reserve, -16.f * cuda::std::numeric_limits<float>::denorm_min());
                    if (capacity <= 0.f) return 0.f;
                    return requested > capacity ? capacity / requested : 1.f;
                };
                op.work.ratio(p) = {limit == FluxLimit::Bounded ? ratio(upper - value, positive) : 1.f, ratio(value - lower, -negative)};
            }
        };

        struct Update {
            template <typename T, typename Old, typename Write>
            __device__ static void run(int3 p, T op, Old initial, Write dst, StageCoefficients stage, float dt) {
                const float q = op.field.load(p);
                dst.store(p, stage.update(initial.load(p), q, dt * op.rate(p)));
            }
        };

        template <typename Old, typename Read, typename Write, typename Faces>
        static void apply(Old initial, Read src, Write dst, Faces faces, StageCoefficients stage, float dt, std::byte* scratch, cuda::stream_ref stream, FluxBoundary bc, float decay) {
            static_assert(Read::Lattice::location == Write::Lattice::location && Read::Lattice::location == Old::Lattice::location);
            static_assert(std::same_as<typename Read::Lattice::Domain, typename Faces::FieldType::Domain>);
            const Transport<Read, Faces> op{src, faces, bc, {scratch}};
            if constexpr (storage == FluxStorage::Stored) ControlVolume<typename Read::Lattice>::template launch<Store>(stream, op);
            if constexpr (limit != FluxLimit::None) ControlVolume<typename Read::Lattice>::template launch<Ratios>(stream, op, dt, decay);
            ControlVolume<typename Read::Lattice>::template launch<Update>(stream, op, initial, dst, stage, dt);
        }

        template <Integration integrator, typename Read, typename Write, typename Faces>
        static void advance(Read src, Write dst, Faces faces, float dt, std::byte* scratch, cuda::stream_ref stream, const auto& boundary) {
            static_assert(limit == FluxLimit::None || integrator != Integration::Midpoint);
            constexpr int count = StageCoefficients::count(integrator);
            const auto bc       = [&](int index) {
                if constexpr (std::same_as<std::remove_cvref_t<decltype(boundary)>, FluxBoundary>) return boundary;
                else return boundary(StageCoefficients::at(integrator, index).input_fraction);
            };
            if constexpr (count == 1) apply(src, src, dst, faces, StageCoefficients::at(integrator, 0), dt, scratch, stream, bc(0), 0.f);
            else {
                typename ControlVolume<typename Read::Lattice>::Scalar::WriteView temp{{reinterpret_cast<float*>(scratch)}};
                auto* work = scratch + Workspace<typename Read::Lattice, integrator>::temporary;
                if constexpr (count == 3) apply(src, src, dst, faces, StageCoefficients::at(integrator, 0), dt, work, stream, bc(0), 0.f);
                if constexpr (count == 3) apply(src, dst, temp, faces, StageCoefficients::at(integrator, 1), dt, work, stream, bc(1), 0.f);
                else apply(src, src, temp, faces, StageCoefficients::at(integrator, 0), dt, work, stream, bc(0), 0.f);
                apply(src, temp, dst, faces, StageCoefficients::at(integrator, count - 1), dt, work, stream, bc(count - 1), 0.f);
            }
        }
    };

    template <Reconstruction scheme, Convection form, Slope slope, FluxStorage storage>
        requires (form == Convection::Conservative || scheme == Reconstruction::Central)
    struct Momentum {
        using Op = Flux<scheme, slope, storage, FluxLimit::None, form>;

        template <typename Velocity>
        using Workspace = ComponentWorkspace<Op, Velocity>;

        template <typename Old, typename Read, typename Write, typename Faces>
        static void apply(Old initial, Read src, Write dst, Faces faces, StageCoefficients stage, float dt, std::byte* scratch, cuda::stream_ref stream, const BoundaryValues<float3>& exterior, unsigned walls) {
            const auto component = [&]<Axis axis>() {
                using Direction = FieldAxis<typename Faces::FieldType::X, axis>;
                const FluxBoundary bc{{Direction::component(exterior.x_low), Direction::component(exterior.x_high), Direction::component(exterior.y_low), Direction::component(exterior.y_high), Direction::component(exterior.z_low), Direction::component(exterior.z_high)}, walls};
                Op::apply(Channel<axis, Old>::select(initial), Channel<axis, Read>::select(src), Channel<axis, Write>::select(dst), faces, stage, dt, scratch, stream, bc, 0.f);
            };
            component.template operator()<Axis::X>();
            component.template operator()<Axis::Y>();
            component.template operator()<Axis::Z>();
        }
    };
}
#endif
