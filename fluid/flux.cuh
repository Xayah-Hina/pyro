#ifndef PYRO_FLUID_FLUX_CUH
#define PYRO_FLUID_FLUX_CUH
#include "types.cuh"
#include "../core/reduction.cuh"
#include "../grid/control_volume.cuh"
#include "../grid/vector_field.cuh"
#include "../numerics/reconstruction.cuh"
#include "flow_boundary.cuh"
#include "integration.cuh"
#include <concepts>
#include <cstddef>
#include <cuda/std/array>
#include <cuda/std/limits>
#include <cuda/stream>

namespace pyro {
    enum struct FluxStorage : unsigned char { Recomputed, Stored };

    struct FluxBoundary {
        BoundaryValues<float> exterior{};
        unsigned walls{};
    };

    struct MassBalance {
        double initial{}, final{}, source{}, decay{}, diffusion{};
        Budget transport{};

        void accumulate(const Budget* stages, Integration method, double dt) {
            for (int i = 0; i < Stage::count(method); ++i) {
                const auto& r      = stages[i];
                const double scale = dt * Stage::at(method, i).weight;
                transport += Budget{0., scale * r.low_x, scale * r.high_x, scale * r.low_y, scale * r.high_y, scale * r.low_z, scale * r.high_z};
            }
        }

        void accumulate_diffusion(const Budget* stages, Splitting splitting, double dt) {
            if (splitting == Splitting::Lie) diffusion -= dt * stages[0].outflow();
            else diffusion -= .5 * dt * (stages[0].outflow() + stages[1].outflow());
        }

        double error() const { return final - initial + transport.outflow() - source - decay - diffusion; }
    };

    template <typename Lattice, Axis axis>
    struct Interface {
        using Geometry              = FieldAxis<Lattice, axis>;
        static constexpr auto n     = ControlVolume<Lattice>::n;
        static constexpr auto shape = [] {
            auto dims = n;
            if constexpr (!Geometry::periodic) ++Geometry::component(dims);
            return dims;
        }();
        static constexpr std::size_t bytes = (sizeof(float) * shape.x * shape.y * shape.z + 15) / 16 * 16;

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
                if constexpr (ComponentAxis::periodic) b = b == 0 ? ComponentAxis::count - 1 : b - 1;
                else {
                    a = min(a, ComponentAxis::count - 1);
                    b = max(0, b - 1);
                }
                return .5f * (face.load(p) + face.load(q));
            }
        }

        template <int order, typename Faces>
        __device__ static float speed(Faces faces, int3 p, unsigned walls) {
            static_assert(order == 2 || order == 4);
            if constexpr (!Geometry::periodic) {
                const int i = Geometry::component(p);
                if ((i == 0 || i == Geometry::count) && (walls & FlowFace::bit(axis, i ? Side::High : Side::Low))) return 0.f;
            }
            const float center = velocity(faces, p);
            if constexpr (order == 4) {
                static_assert(Lattice::location == Location::Cell && Lattice::periodic == PeriodicAxes::XYZ);
                const float a = velocity(faces, ControlVolume<Lattice>::template shift<axis>(p, -1));
                const float b = velocity(faces, ControlVolume<Lattice>::template shift<axis>(p, 1));
                return center + ((center - a) + (center - b)) / 24.f;
            } else return center;
        }
    };

    template <Reconstruction scheme, Slope slope, FluxStorage storage, FluxLimit limit, Convection form, FaceIntegration integration, int divergence_order>
        requires (limit == FluxLimit::None || form == Convection::Conservative) && (divergence_order == 2 || divergence_order == 4)
    struct Flux {
        static constexpr auto limiting  = limit;
        static constexpr int divergence = divergence_order;

        template <typename Lattice>
        struct Workspace {
            static constexpr auto x                 = Interface<Lattice, Axis::X>::bytes;
            static constexpr auto y                 = Interface<Lattice, Axis::Y>::bytes;
            static constexpr auto z                 = Interface<Lattice, Axis::Z>::bytes;
            static constexpr std::size_t flux_bytes = storage == FluxStorage::Stored ? x + y + z : 0;
            static constexpr std::size_t alignment  = alignof(float2);
            static constexpr std::size_t byte_count = flux_bytes + (limit == FluxLimit::None ? 0 : 2 * ControlVolume<Lattice>::bytes);
            using Reduction                         = TransformReduce<ControlVolume<Lattice>::count, 256, 4096>;

            std::byte* data;

            static constexpr std::size_t required_bytes(bool balance) { return byte_count + (balance ? Reduction::template byte_count<Budget> : 0); }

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
                if constexpr (FieldAxis<Lattice, axis>::periodic) {
                    if (unsigned(i) >= FieldAxis<Lattice, axis>::length) i = FieldAxis<Lattice, axis>::wrap(i);
                } else i = max(0, min(FieldAxis<Lattice, axis>::count - 1, i));
                return field.load(p);
            }

            template <Axis axis>
            __device__ float speed(int3 p) const {
                return Interface<Lattice, axis>::template speed<divergence_order>(faces, p, bc.walls);
            }

            template <Axis axis>
            __device__ float2 reconstruct(int3 p) const {
                const float u = speed<axis>(p);
                const int up  = u >= 0.f ? -1 : 0;
                return {u, ReconstructionScheme<scheme, slope>::at([&](int delta) { return sample<axis>(p, up + (u >= 0.f ? delta : -delta)); })};
            }

            template <Axis axis>
            __device__ float average_product(int3 p) const {
                static_assert(Lattice::location == Location::Cell && Lattice::periodic == PeriodicAxes::XYZ);
                constexpr auto a = Axis((int(axis) + 1) % 3), b = Axis((int(axis) + 2) % 3);
                const float2 center = reconstruct<axis>(p);
                const auto line     = [&]<Axis transverse>() {
                    const auto read = [&](int i) { return reconstruct<axis>(Volume::template shift<transverse>(p, i)); };
                    const auto m = read(-2), l = read(-1), r = read(1), h = read(2);
                    const auto derivative = [](float m, float l, float c, float r, float h) { return float3{(8.f * (r - l) - (h - m)) / 12.f, (l - c) + (r - c), .5f * (h - m) - (r - l)}; };
                    const auto u          = derivative(m.x, l.x, center.x, r.x, h.x);
                    const auto q          = derivative(m.y, l.y, center.y, r.y, h.y);
                    return u.x * q.x / 12.f + (u.y * q.y - u.x * q.z - u.z * q.x) / 720.f;
                };
                const auto corner = [&](int i, int j) { return reconstruct<axis>(Volume::template shift<a>(Volume::template shift<b>(p, j), i)); };
                const auto ll = corner(-1, -1), rr = corner(1, 1), lr = corner(-1, 1), rl = corner(1, -1);
                const float cross = ((ll.x - lr.x) + (rr.x - rl.x)) * ((ll.y - lr.y) + (rr.y - rl.y)) / 2304.f;
                return center.x * center.y + line.template operator()<a>() + line.template operator()<b>() + cross;
            }

            template <Axis axis, bool low>
            __device__ float face(int3 p) const {
                const float u = speed<axis>(p);
                if constexpr (!FieldAxis<Lattice, axis>::periodic) {
                    const int i = FieldAxis<Lattice, axis>::component(p);
                    if (i == 0) return u * (u > 0.f ? bc.exterior.at(axis, Side::Low) : sample<axis>(p, 0));
                    if (i == FieldAxis<Lattice, axis>::count) return u * (u < 0.f ? bc.exterior.at(axis, Side::High) : sample<axis>(p, -1));
                }
                const int up = u >= 0.f ? -1 : 0;
                if constexpr (low) return u * sample<axis>(p, up);
                else if constexpr (integration == FaceIntegration::Transverse) return average_product<axis>(p);
                else return u * reconstruct<axis>(p).y;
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
                    if constexpr (!FieldAxis<Lattice, axis>::periodic) {
                        const int i = FieldAxis<Lattice, axis>::component(p);
                        if (i == 0 || i == FieldAxis<Lattice, axis>::count) return hi;
                    }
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
                        if constexpr (!FieldAxis<Lattice, axis>::periodic) {
                            if (FieldAxis<Lattice, axis>::component(p) == 0 && left > 0.f) a = bc.exterior.at(axis, Side::Low) - q;
                            if (FieldAxis<Lattice, axis>::component(r) == FieldAxis<Lattice, axis>::count && right < 0.f) b = q - bc.exterior.at(axis, Side::High);
                        }
                        const float adv = left * a + right * b;
                        if constexpr (form == Convection::Advective) delta = adv;
                        else delta = .5f * (delta + adv);
                    }
                    return delta / (FieldAxis<Lattice, axis>::spacing * Volume::template fraction<axis>(p));
                };
                return derivative.template operator()<Axis::X>() + derivative.template operator()<Axis::Y>() + derivative.template operator()<Axis::Z>();
            }

            using Partial = Budget;

            __device__ void accumulate(Budget& sum, unsigned i) const {
                const int3 p        = Volume::index(i);
                const double volume = double(Volume::weight(p)) * Lattice::Domain::cell_volume;
                sum.mass += volume * field.load(p);
                const auto side = [&]<Axis axis>(double& low, double& upper) {
                    if constexpr (!FieldAxis<Lattice, axis>::periodic) {
                        const double area = volume / (FieldAxis<Lattice, axis>::spacing * Volume::template fraction<axis>(p));
                        if (FieldAxis<Lattice, axis>::component(p) == 0) low -= area * limited<axis>(p);
                        if (FieldAxis<Lattice, axis>::component(p) == FieldAxis<Lattice, axis>::count - 1) upper += area * limited<axis>(Interface<Lattice, axis>::right(p));
                    }
                };
                side.template operator()<Axis::X>(sum.low_x, sum.high_x);
                side.template operator()<Axis::Y>(sum.low_y, sum.high_y);
                side.template operator()<Axis::Z>(sum.low_z, sum.high_z);
            }

            __device__ void finish(Budget sum, Budget& output) const { output = sum; }
        };

        struct Store {
            template <typename T>
            __device__ static void run(int3 p, T op) {
                const auto save = [&]<Axis axis>() {
                    op.work.template flux<axis>(p) = op.template face<axis, false>(p);
                    if constexpr (!FieldAxis<typename T::Lattice, axis>::periodic)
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
                        if constexpr (!Geometry::periodic)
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
            __device__ static void run(int3 p, T op, Old initial, Write dst, Stage stage, float dt) {
                const float q = op.field.load(p);
                dst.store(p, stage.update(initial.load(p), q, dt * op.rate(p)));
            }
        };

        template <typename Old, typename Read, typename Write, typename Faces>
        static void apply(Old initial, Read src, Write dst, Faces faces, Stage stage, float dt, std::byte* scratch, cuda::stream_ref stream, FluxBoundary bc, Budget* budget, float decay) {
            static_assert(Read::Lattice::location == Write::Lattice::location && Read::Lattice::location == Old::Lattice::location);
            static_assert(Read::Lattice::periodic == Faces::FieldType::periodic && std::same_as<typename Read::Lattice::Domain, typename Faces::FieldType::Domain>);
            const Transport<Read, Faces> op{src, faces, bc, {scratch}};
            if constexpr (storage == FluxStorage::Stored) ControlVolume<typename Read::Lattice>::template launch<Store>(stream, op);
            if constexpr (limit != FluxLimit::None) ControlVolume<typename Read::Lattice>::template launch<Ratios>(stream, op, dt, decay);
            if (budget) Workspace<typename Read::Lattice>::Reduction::template apply<false>(op, budget, scratch + Workspace<typename Read::Lattice>::byte_count, stream, nullptr);
            ControlVolume<typename Read::Lattice>::template launch<Update>(stream, op, initial, dst, stage, dt);
        }

        template <Integration method, typename Lattice>
        static constexpr std::size_t byte_count(bool balance) {
            return Workspace<Lattice>::required_bytes(balance) + (method == Integration::Euler ? 0 : ControlVolume<Lattice>::bytes);
        }

        template <Integration method, typename Read, typename Write, typename Faces>
        static void advance(Read src, Write dst, Faces faces, float dt, std::byte* scratch, cuda::stream_ref stream, const auto& boundary, Budget* budget) {
            static_assert(limit == FluxLimit::None || method != Integration::Midpoint);
            constexpr int count = Stage::count(method);
            const auto bc = [&](int index) {
                if constexpr (std::same_as<std::remove_cvref_t<decltype(boundary)>, FluxBoundary>) return boundary;
                else return boundary(Stage::at(method, index).input);
            };
            if constexpr (count == 1) apply(src, src, dst, faces, Stage::at(method, 0), dt, scratch, stream, bc(0), budget, 0.f);
            else {
                typename ControlVolume<typename Read::Lattice>::Scalar::WriteView temp{{reinterpret_cast<float*>(scratch)}};
                auto* work = scratch + ControlVolume<typename Read::Lattice>::bytes;
                if constexpr (count == 3) apply(src, src, dst, faces, Stage::at(method, 0), dt, work, stream, bc(0), budget, 0.f);
                if constexpr (count == 3) apply(src, dst, temp, faces, Stage::at(method, 1), dt, work, stream, bc(1), budget ? budget + 1 : nullptr, 0.f);
                else apply(src, src, temp, faces, Stage::at(method, 0), dt, work, stream, bc(0), budget, 0.f);
                apply(src, temp, dst, faces, Stage::at(method, count - 1), dt, work, stream, bc(count - 1), budget ? budget + count - 1 : nullptr, 0.f);
            }
        }
    };
}
#endif
