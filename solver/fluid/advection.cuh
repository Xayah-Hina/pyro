#ifndef PYRO_SOLVER_FLUID_ADVECTION_CUH
#define PYRO_SOLVER_FLUID_ADVECTION_CUH
#include "flow_boundary.cuh"
#include "solver/core/block.cuh"
#include "solver/core/memory.cuh"
#include "solver/grid/boundary.cuh"
#include "solver/grid/field.cuh"
#include "solver/grid/grid.cuh"
#include "solver/grid/types.cuh"
#include "solver/grid/vector_field.cuh"
#include "solver/numerics/sampling.cuh"
#include "solver/numerics/transfer.cuh"
#include "trajectory.cuh"
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cuda/cmath>
#include <cuda/launch>
#include <cuda/std/array>
#include <cuda/std/bit>
#include <cuda/std/tuple>
#include <cuda/stream>
#include <cuda_runtime.h>
#include <type_traits>

namespace pyro {
    enum struct AdvectionMethod : unsigned char { SemiLagrangian, MacCormack, BFECC };
    enum struct Limiter : unsigned char { None, Clamp, Revert };

    template <bool velocity>
    struct AdvectionBoundary : FlowBoundary {
        static constexpr bool transports_velocity = velocity;
        constexpr explicit AdvectionBoundary(const FlowConditions& conditions)
            : FlowBoundary(conditions) {}

        template <typename T, Axis component>
        constexpr Boundary<T> extension() const {
            Boundary<T> rules{};
            const auto mode = [&](Axis axis, Side side) {
                if (!(walls & FlowFace::bit(axis, side))) return Extension::Clamp;
                if constexpr (!velocity) return Extension::Even;
                if constexpr (std::same_as<T, float>) return axis == component ? Extension::Odd : Extension::Even;
                return Extension::Constrained;
            };
            rules.extension = {mode(Axis::X, Side::Low), mode(Axis::X, Side::High), mode(Axis::Y, Side::Low), mode(Axis::Y, Side::High), mode(Axis::Z, Side::Low), mode(Axis::Z, Side::High)};
            if constexpr (velocity && std::same_as<T, float3>) {
                rules.conditions[0].x_low = rules.conditions[0].x_high = {Condition::Dirichlet};
                rules.conditions[1].y_low = rules.conditions[1].y_high = {Condition::Dirichlet};
                rules.conditions[2].z_low = rules.conditions[2].z_high = {Condition::Dirichlet};
            }
            return rules;
        }

        template <typename Domain>
        __device__ static float3 restrict_point(float3 p) {
            constexpr auto n = Domain::resolution;
            p.x              = fminf(fmaxf(p.x, 0.f), n.x);
            p.y              = fminf(fmaxf(p.y, 0.f), n.y);
            p.z              = fminf(fmaxf(p.z, 0.f), n.z);
            return p;
        }

        template <typename Domain, TraceDirection direction, typename Read>
        __device__ bool intersect(float3 start, float3& end, float t0, float t1, const Read& read, TraceResult& result) const {
            constexpr auto n = Domain::resolution;
            float fraction   = 2.f;
            const auto test  = [&]<Axis axis>(float a, float b, float length) {
                if (!((b <= 0.f && b < a) || (b >= length && b > a))) return;
                const auto side = b <= 0.f ? Side::Low : Side::High;
                if (walls & FlowFace::bit(axis, side)) {
                    result.event = TraceEvent::WallContact;
                    return;
                }
                const float lambda = ((side == Side::Low ? 0.f : length) - a) / (b - a);
                if (lambda < fraction) {
                    fraction    = lambda;
                    result.axis = axis;
                    result.side = side;
                }
            };
            test.template operator()<Axis::X>(start.x, end.x, n.x);
            test.template operator()<Axis::Y>(start.y, end.y, n.y);
            test.template operator()<Axis::Z>(start.z, end.z, n.z);
            if (fraction > 1.f) {
                end = restrict_point<Domain>(end);
                return false;
            }
            auto p       = restrict_point<Domain>({fmaf(fraction, end.x - start.x, start.x), fmaf(fraction, end.y - start.y, start.y), fmaf(fraction, end.z - start.z, start.z)});
            auto& normal = result.axis == Axis::X ? p.x : result.axis == Axis::Y ? p.y : p.z;
            normal       = result.side == Side::Low ? 0.f : static_cast<float>(result.axis == Axis::X ? n.x : result.axis == Axis::Y ? n.y : n.z);
            result.point = p;
            result.time  = fmaf(fraction, t1 - t0, t0);
            result.event = TraceEvent::Outflow;
            if constexpr (direction == TraceDirection::Backward) {
                const auto v  = read(p, result.time);
                const float u = result.axis == Axis::X ? v.x : result.axis == Axis::Y ? v.y : v.z;
                if (result.side == Side::Low ? u > 0.f : u < 0.f) result.event = TraceEvent::Inflow;
            }
            return true;
        }

        template <Axis component, bool vector = velocity, typename View, typename Inspect>
        __device__ auto load(View field, int3 index, const Inspect& inspect) const {
            unsigned reflected = 0;
            const auto fold    = [&]<Axis axis>() {
                using Geometry = BoundaryAxis<typename View::Lattice, axis>;
                int& i         = Geometry::component(index);
                while (static_cast<unsigned>(i) >= Geometry::count) {
                    const auto side = i < 0 ? Side::Low : Side::High;
                    if (!(walls & FlowFace::bit(axis, side))) {
                        i = i < 0 ? 0 : Geometry::count - 1;
                        break;
                    }
                    i = Geometry::mirror(i, side);
                    if constexpr (vector) reflected ^= Geometry::bit;
                }
            };
            fold.template operator()<Axis::X>();
            fold.template operator()<Axis::Y>();
            fold.template operator()<Axis::Z>();
            if constexpr (!std::is_null_pointer_v<Inspect>) inspect(index);
            auto value = field.load(index);
            if constexpr (vector && std::same_as<typename View::FieldType::Value, float3>) {
                if (reflected & 1u) value.x = -value.x;
                if (reflected & 2u) value.y = -value.y;
                if (reflected & 4u) value.z = -value.z;
            } else if constexpr (vector) {
                if (reflected & (1u << static_cast<int>(component))) value = -value;
            }
            return value;
        }

        template <Filter filter, Axis component, bool vector, typename View, typename Inspect>
        __device__ auto sample(View field, float3 point, const Inspect& inspect) const {
            constexpr auto n = View::Lattice::active_box.extent;
            const auto p     = View::Lattice::Domain::template grid_to_index<View::Lattice::location>(point);
            const typename Sampler<filter, true>::Stencil stencil{p, n};
            if constexpr (std::is_null_pointer_v<Inspect>) {
                if (stencil.interior(n)) return stencil.evaluate([&](int3 i) { return field.load(i); });
                return stencil.evaluate([&](int3 i) { return load<component, vector>(field, i, nullptr); });
            } else {
                const auto active = [](float coordinate, int i) { return coordinate != floorf(coordinate) || coordinate == i; };
                const auto used   = [&](int3 i) {
                    if constexpr (filter == Filter::Nearest) return true;
                    else return active(p.x, i.x) && active(p.y, i.y) && active(p.z, i.z);
                };
                if (stencil.interior(n)) {
                    return stencil.evaluate([&](int3 i) {
                        if (used(i)) inspect(i);
                        return field.load(i);
                    });
                }
                return stencil.evaluate([&](int3 i) {
                    return load<component, vector>(field, i, [&](int3 j) {
                        if (used(i)) inspect(j);
                    });
                });
            }
        }

        template <Filter filter, typename View>
        __device__ float3 carrier(View field, float3 point) const {
            if constexpr (View::FieldType::vector_layout == VectorLayout::Cell) {
                auto v            = sample<filter, Axis::X, true>(field.velocity, point, nullptr);
                constexpr auto n  = View::FieldType::Domain::resolution;
                const auto normal = [&](Axis axis, float p, float extent, float& u) {
                    const Side side      = p < .5f ? Side::Low : Side::High;
                    const float distance = side == Side::Low ? p : extent - p;
                    const unsigned bit   = FlowFace::bit(axis, side);
                    if (distance >= .5f || !(fixed & bit)) return;
                    if constexpr (filter != Filter::Nearest)
                        if (walls & bit) return;
                    const float speed = walls & bit ? 0.f : FlowFace::normal_sign(side) * field.normal.at(axis, side);
                    u                 = fmaf(2.f * distance, u - speed, speed);
                };
                normal(Axis::X, point.x, n.x, v.x);
                normal(Axis::Y, point.y, n.y, v.y);
                normal(Axis::Z, point.z, n.z, v.z);
                return v;
            } else return {sample<filter, Axis::X, true>(field.x, point, nullptr), sample<filter, Axis::Y, true>(field.y, point, nullptr), sample<filter, Axis::Z, true>(field.z, point, nullptr)};
        }

        template <Axis component, typename Lattice, typename T>
        __device__ T constrain(int3 index, T value) const {
            if constexpr (velocity) {
                const auto zero = [&]<Axis axis>() {
                    using Geometry = FieldAxis<Lattice, axis>;
                    if constexpr (Geometry::on_grid && (std::same_as<T, float3> || component == axis)) {
                        const int i = Geometry::component(index);
                        if ((i == 0 && (walls & FlowFace::bit(axis, Side::Low))) || (i == Geometry::length && (walls & FlowFace::bit(axis, Side::High)))) {
                            if constexpr (std::same_as<T, float3>) Geometry::component(value) = 0.f;
                            else value = 0.f;
                        }
                    }
                };
                zero.template operator()<Axis::X>();
                zero.template operator()<Axis::Y>();
                zero.template operator()<Axis::Z>();
            }
            return value;
        }
    };

    template <TrajectoryTexture Field>
    struct TextureSource {
        using FieldType = Field;
        using Sampler   = TextureSampler<Field>;
        typename Field::ReadView field;
        std::conditional_t<Sampler::planar, cuda::std::array<cudaTextureObject_t, 3>, cudaTextureObject_t> textures;
    };

    namespace detail {
        template <typename Read, typename Write, Filter filter, typename Rules, typename Values>
        concept TransportPair = SameGrid<Read, Write> && WritableField<Write> && std::same_as<typename Read::FieldType::Value, typename Write::FieldType::Value> && (std::same_as<Read, typename Read::FieldType::ReadView> || (filter == Filter::Trilinear && std::same_as<Read, TextureSource<typename Read::FieldType>>) ) && std::same_as<Rules, AdvectionBoundary<Rules::transports_velocity>> && (!Rules::transports_velocity || std::same_as<typename Read::FieldType::Value, float3>) && (std::same_as<Values, BoundaryValues<typename Read::FieldType::Value>> || std::same_as<Values, TransportValues<typename Read::FieldType::Value>>);

        template <typename Lattice>
        concept LinearPrediction = (Lattice::layout != Storage::Array) && (std::same_as<typename Lattice::Format, FP32> || std::same_as<typename Lattice::Format, FP32x2> || std::same_as<typename Lattice::Format, FP32x4>);

        template <typename Trace, Filter filter, typename... Frames>
        struct FusedTrace {
            using Domain = typename Trace::Domain;
            float dt;
            cuda::std::tuple<Frames...> frames;

            template <TraceDirection direction, Location site, typename Rules>
            __device__ auto at(int3 index, const Rules& rules) const {
                if constexpr (sizeof...(Frames) == 1) return Trace::template trace_at<direction, site, filter>(index, dt, rules, cuda::std::get<0>(frames));
                else return Trace::template trace_at<direction, site, filter>(index, dt, rules, cuda::std::get<0>(frames), cuda::std::get<1>(frames));
            }
        };

        template <typename GridType, typename... Maps>
        struct MappedTrace {
            using Domain = GridType;
            cuda::std::tuple<Maps...> maps;

            template <TraceDirection direction, Location site, typename Rules>
            __device__ auto at(int3 index, const Rules&) const {
                const auto& view = []<typename Group>(const Group& group) -> const auto& {
                    if constexpr (requires { typename Group::Lattice; }) return group;
                    else if constexpr (site == Location::FaceX || site == Location::EdgeX) return cuda::std::get<0>(group);
                    else if constexpr (site == Location::FaceY || site == Location::EdgeY) return cuda::std::get<1>(group);
                    else return cuda::std::get<2>(group);
                }(cuda::std::get<direction == TraceDirection::Backward ? 0 : 1>(maps));
                using View = std::remove_cvref_t<decltype(view)>;
                static_assert(EventMap<View, Domain, false> && View::Lattice::location == site);
                return TraceResult::unpack<Domain, direction>(view.load(index));
            }
        };

        template <typename Field>
        struct Validity {
            static constexpr auto n               = Field::ReadView::Lattice::active_box.extent;
            static constexpr int words_per_row    = cuda::ceil_div(n.x, 32);
            static constexpr std::size_t words    = static_cast<std::size_t>(words_per_row) * n.y * n.z;
            static constexpr std::size_t elements = Field::ReadView::Lattice::active_box.size() * (std::same_as<typename Field::Value, float3> ? 3 : 1);

            template <Axis>
            static constexpr std::size_t offset = 0;

            __device__ static int word(int3 i) { return (i.x >> 5) + words_per_row * (i.y + n.y * i.z); }
            __device__ static bool test(const unsigned* bits, int3 i) { return (bits[word(i)] & (1u << (i.x & 31))) != 0; }
        };

        template <typename Field>
            requires std::is_void_v<typename Field::ReadView::Lattice>
        struct Validity<Field> {
            using X                                     = Validity<typename Field::X>;
            using Y                                     = Validity<typename Field::Y>;
            using Z                                     = Validity<typename Field::Z>;
            static constexpr std::size_t words          = X::words + Y::words + Z::words;
            static constexpr std::size_t elements       = X::elements + Y::elements + Z::elements;
            static constexpr std::size_t plane_words    = std::max({X::words, Y::words, Z::words});
            static constexpr std::size_t plane_elements = std::max({X::elements, Y::elements, Z::elements});

            template <Axis axis>
            static constexpr std::size_t offset = axis == Axis::X ? 0
                                                : axis == Axis::Y ? X::words
                                                                  : X::words + Y::words;
        };

        enum struct AdvectionPass : unsigned char { Predict, Reverse, Finish };

        template <typename Scheme, AdvectionPass pass, Axis axis, bool record, typename Write, typename Paths, typename Rules, typename Values, typename Read, typename Intermediate, typename Error>
        __global__ void advect_field(Block3D::Config config, Write dst, Paths paths, Rules rules, Values values, unsigned* prediction, unsigned* correction, Read src, Intermediate intermediate, Error error) {
            constexpr auto n     = Write::Lattice::active_box.extent;
            constexpr auto block = Block3D::threads;
            const int3 index     = cuda::gpu_thread.index_as<int>(cuda::grid, config);
            if constexpr (n.y % block.y != 0)
                if (index.y >= n.y) return;
            if constexpr (n.z % block.z != 0)
                if (index.z >= n.z) return;
            bool valid = n.x % block.x == 0 || index.x < n.x;
            if (valid) {
                auto value = Scheme::template at<pass, axis, Write>(index, paths, rules, values, prediction, correction, valid, src, intermediate, error);
                value      = rules.template constrain<axis, typename Write::Lattice>(index, value);
                dst.store(index, value);
            }
            if constexpr (record) {
                const unsigned bits = __ballot_sync(0xffffffffu, valid);
                if (cuda::gpu_thread.rank(cuda::warp) == 0) {
                    auto* output                                             = pass == AdvectionPass::Predict ? prediction : correction;
                    output[Validity<typename Write::FieldType>::word(index)] = bits;
                }
            }
        }
    }

    template <AdvectionMethod method, typename Source, typename Target, bool reuse_target>
        requires (!reuse_target || (method == AdvectionMethod::BFECC && (detail::LinearPrediction<typename Target::WriteView::Lattice> || detail::LinearPrediction<typename Target::X>) ))
    struct AdvectionWorkspace {
        using Format = std::conditional_t<std::same_as<typename Source::Value, float2>, FP32x2, std::conditional_t<std::same_as<typename Source::Value, float4>, FP32x4, FP32>>;

        static constexpr bool split   = std::is_void_v<typename Source::ReadView::Lattice> && std::is_void_v<typename Target::ReadView::Lattice>;
        static constexpr bool predict = method != AdvectionMethod::SemiLagrangian;
        static constexpr bool correct = predict && (method == AdvectionMethod::BFECC || !detail::same_site<Source, Target>);

        template <typename Layout, bool mask>
        static constexpr std::size_t count() {
            if constexpr (split) return mask ? detail::Validity<Layout>::plane_words : detail::Validity<Layout>::plane_elements;
            else return mask ? detail::Validity<Layout>::words : detail::Validity<Layout>::elements;
        }

        static constexpr std::size_t prediction_count = predict && !reuse_target ? count<Target, false>() : 0;
        static constexpr std::size_t elements         = prediction_count + (correct ? count<Source, false>() : 0);
        static constexpr std::size_t prediction_words = predict ? count<Target, true>() : 0;
        static constexpr std::size_t correction_words = correct ? count<Source, true>() : 0;
        static constexpr std::size_t alignment        = std::max(alignof(typename Format::Element), alignof(unsigned));
        static constexpr std::size_t byte_count       = elements * sizeof(typename Format::Element) + (prediction_words + correction_words) * sizeof(unsigned);

        typename Format::Element* data;

        explicit AdvectionWorkspace(std::byte* storage)
            requires (predict)
            : data(reinterpret_cast<typename Format::Element*>(storage)) {}

        template <typename Layout>
        auto view(std::size_t offset) const {
            auto base = data + offset;
            if constexpr (std::same_as<typename Source::Value, float3> && !split) {
                using Temp       = VectorField<typename Source::Domain, FP32, Layout::vector_layout, Storage::Linear, NoGhost>;
                constexpr auto x = Temp::X::active_box.size();
                constexpr auto y = Temp::Y::active_box.size();
                return typename Temp::WriteView{{{base}}, {{base + x}}, {{base + x + y}}};
            } else {
                return typename Field<typename Source::Domain, Format, Layout::location, Storage::Linear, NoGhost>::WriteView{{base}};
            }
        }
    };

    template <AdvectionMethod method, Filter value_filter, Limiter limiter, int transfer_order>
        requires (transfer_order == 2 || transfer_order == 4)
    struct Advection {
        static constexpr bool corrected = method != AdvectionMethod::SemiLagrangian;

        template <typename Source, typename Target, bool reuse_target>
        using Workspace = AdvectionWorkspace<method, Source, Target, reuse_target>;

        template <Axis axis, bool use_linear, typename Read, typename T, typename Rules>
        __device__ static T limit(Read src, float3 point, T candidate, const Rules& rules) {
            if constexpr (limiter == Limiter::None) return candidate;
            else if constexpr (requires { src.field; }) return limit<axis, use_linear>(src.field, point, candidate, rules);
            else if constexpr (std::is_void_v<typename Read::Lattice>) {
                if constexpr (std::same_as<T, float>) return limit<axis, use_linear>(FieldAxis<typename Read::FieldType::X, axis>::component(src), point, candidate, rules);
                else return float3{limit<Axis::X, use_linear>(src.x, point, candidate.x, rules), limit<Axis::Y, use_linear>(src.y, point, candidate.y, rules), limit<Axis::Z, use_linear>(src.z, point, candidate.z, rules)};
            } else {
                constexpr auto n = Read::Lattice::active_box.extent;
                const Sampler<Filter::Trilinear, true>::Stencil stencil{Read::Lattice::Domain::template grid_to_index<Read::Lattice::location>(point), n};
                const bool interior    = stencil.interior(n);
                constexpr int channels = sizeof(T) / sizeof(float);
                constexpr int width    = field_channels<typename Read::FieldType>;
                constexpr int first    = channels == width ? 0 : static_cast<int>(axis);
                cuda::std::array<float, width> low, high, base{};
#pragma unroll
                for (int c = 0; c < width; ++c) {
                    low[c]  = FLT_MAX;
                    high[c] = -FLT_MAX;
                }
                const auto read = [&](int3 index) {
                    const auto value = interior ? src.load(index) : rules.template load<axis>(src, index, nullptr);
                    const auto data  = cuda::std::bit_cast<cuda::std::array<float, width>>(value);
#pragma unroll
                    for (int c = 0; c < width; ++c) {
                        low[c]  = fminf(low[c], data[c]);
                        high[c] = fmaxf(high[c], data[c]);
                    }
                    return value;
                };
                if constexpr (use_linear || limiter == Limiter::Revert) base = cuda::std::bit_cast<cuda::std::array<float, width>>(stencil.evaluate(read));
                else {
#pragma unroll
                    for (int i = 0; i < 8; ++i) read({stencil.x.base + (i & 1), stencil.y.base + ((i >> 1) & 1), stencil.z.base + (i >> 2)});
                }

                auto result = cuda::std::bit_cast<cuda::std::array<float, channels>>(candidate);
#pragma unroll
                for (int c = 0; c < channels; ++c) {
                    const int i = first + c;
                    if constexpr (use_linear) result[c] = base[i];
                    else if constexpr (limiter == Limiter::Revert) {
                        if (result[c] < low[i] || result[c] > high[i]) result[c] = base[i];
                    }
                    result[c] = fminf(fmaxf(result[c], low[i]), high[i]);
                }
                return cuda::std::bit_cast<T>(result);
            }
        }

        template <Axis component, typename Read, typename Rules>
        __device__ static auto sample(Read src, float3 point, const Rules& rules) {
            if constexpr (requires { src.textures; }) return Read::Sampler::sample(src.textures, point);
            else if constexpr (std::is_void_v<typename Read::Lattice>) {
                return float3{rules.template sample<value_filter, Axis::X, Rules::transports_velocity>(src.x, point, nullptr), rules.template sample<value_filter, Axis::Y, Rules::transports_velocity>(src.y, point, nullptr), rules.template sample<value_filter, Axis::Z, Rules::transports_velocity>(src.z, point, nullptr)};
            } else return rules.template sample<value_filter, component, Rules::transports_velocity>(src, point, nullptr);
        }

        template <detail::AdvectionPass pass, Axis axis, typename Write, typename Paths, typename Rules, typename Values, typename Read, typename Intermediate, typename Error>
        __device__ static auto at(int3 index, const Paths& paths, const Rules& rules, const Values& values, const unsigned* prediction, const unsigned* correction, bool& valid, Read src, Intermediate intermediate, Error error) {
            using Value            = typename Write::FieldType::Value;
            constexpr auto site    = Write::Lattice::location;
            constexpr int channels = sizeof(Value) / sizeof(float);
            const auto select      = [](auto result) {
                if constexpr (std::same_as<decltype(result), Value>) return result;
                else return FieldAxis<typename Write::Lattice, axis>::component(result);
            };
            const auto read_valid = [&]<bool transfer, typename View, typename Boundary>(View field, float3 point, const unsigned* mask, const Boundary& boundary) {
                constexpr bool vector = Boundary::transports_velocity;
                const auto gather     = [&]<Axis a, typename Plane>(Plane plane) {
                    constexpr auto offset = detail::Validity<typename View::FieldType>::template offset<a>;
                    const auto inspect    = [&](int3 i) { valid &= detail::Validity<typename Plane::FieldType>::test(mask + offset, i); };
                    if constexpr (transfer) {
                        constexpr auto source = Plane::Lattice::location;
                        return Transfer<transfer_order>::template stencil<source, site>(index, [&](int3 i) { return boundary.template load<a, vector>(plane, i, inspect); });
                    } else return boundary.template sample<value_filter, a, vector>(plane, point, inspect);
                };
                if constexpr (std::is_void_v<typename View::Lattice>) {
                    return float3{gather.template operator()<Axis::X>(field.x), gather.template operator()<Axis::Y>(field.y), gather.template operator()<Axis::Z>(field.z)};
                } else return gather.template operator()<axis>(field);
            };

            if constexpr (pass == detail::AdvectionPass::Predict) {
                const auto trace = paths.template at<TraceDirection::Backward, site>(index, rules);
                valid            = trace.event == TraceEvent::Interior;
                if (trace.event == TraceEvent::Inflow) {
                    if constexpr (requires { values.current; }) return select(values.at(trace.axis, trace.side, trace.time));
                    else return select(values.at(trace.axis, trace.side));
                }

                if constexpr (!corrected && limiter != Limiter::None && value_filter == Filter::Trilinear && !requires { src.textures; }) {
                    return limit<axis, true>(src, trace.point, Value{}, rules);
                } else {
                    const auto value = select(sample<axis>(src, trace.point, rules));
                    if constexpr (corrected)
                        if (valid) return value;
                    return limit<axis, false>(src, trace.point, value, rules);
                }
            } else if constexpr (pass == detail::AdvectionPass::Reverse) {
                constexpr bool same = method == AdvectionMethod::MacCormack && detail::same_site<typename Read::FieldType, typename Intermediate::FieldType>;
                if constexpr (same)
                    if (!detail::Validity<typename Write::FieldType>::test(prediction, index)) return intermediate.load(index);
                const auto trace = paths.template at<TraceDirection::Forward, site>(index, rules);
                const auto back  = [&] {
                    valid = trace.event == TraceEvent::Interior;
                    if (!valid) return Value{};
                    return select(read_valid.template operator()<false>(intermediate, trace.point, prediction, rules));
                }();

                const auto original = [&] {
                    if constexpr (requires { src.field; }) return src.field.load(index);
                    else return src.load(index);
                }();
                const auto old     = cuda::std::bit_cast<cuda::std::array<float, channels>>(original);
                const auto reverse = cuda::std::bit_cast<cuda::std::array<float, channels>>(back);
                cuda::std::array<float, channels> delta;
#pragma unroll
                for (int c = 0; c < channels; ++c) delta[c] = .5f * (old[c] - reverse[c]);

                if constexpr (method == AdvectionMethod::BFECC) {
#pragma unroll
                    for (int c = 0; c < channels; ++c) delta[c] += old[c];
                    return cuda::std::bit_cast<Value>(delta);
                } else if constexpr (same) {
                    auto result = cuda::std::bit_cast<cuda::std::array<float, channels>>(intermediate.load(index));
                    if (valid) {
#pragma unroll
                        for (int c = 0; c < channels; ++c) result[c] += delta[c];
                    }
                    const auto value = cuda::std::bit_cast<Value>(result);
                    if constexpr (limiter == Limiter::None) return value;
                    else return limit<axis, false>(src, paths.template at<TraceDirection::Backward, site>(index, rules).point, value, rules);
                } else return cuda::std::bit_cast<Value>(delta);
            } else {
                if (!detail::Validity<typename Write::FieldType>::test(prediction, index)) return intermediate.load(index);
                if constexpr (method == AdvectionMethod::BFECC) {
                    const auto point = paths.template at<TraceDirection::Backward, site>(index, rules).point;
                    const auto value = select(read_valid.template operator()<false>(error, point, correction, rules));
                    return limit<axis, false>(src, point, valid ? value : intermediate.load(index), rules);
                } else {
                    const auto delta = read_valid.template operator()<true>(error, {}, correction, rules);

                    const auto offset = cuda::std::bit_cast<cuda::std::array<float, channels>>(delta);
                    auto result       = cuda::std::bit_cast<cuda::std::array<float, channels>>(intermediate.load(index));
                    if (valid) {
#pragma unroll
                        for (int c = 0; c < channels; ++c) result[c] += offset[c];
                    }
                    const auto value = cuda::std::bit_cast<Value>(result);
                    if constexpr (limiter == Limiter::None) return value;
                    else return limit<axis, false>(src, paths.template at<TraceDirection::Backward, site>(index, rules).point, value, rules);
                }
            }
        }

        template <typename Trace, Filter velocity_filter, typename Read, typename Write, typename Frame, typename Rules, typename Values>
            requires (method == AdvectionMethod::SemiLagrangian) && detail::TransportPair<Read, Write, value_filter, Rules, Values>
        static void apply(Read src, Write dst, Frame velocity, const Rules& rules, const Values& values, float dt, cuda::stream_ref stream) {
            const detail::FusedTrace<Trace, velocity_filter, Frame> paths{dt, {velocity}};
            launch<detail::AdvectionPass::Predict, Axis::X, false>(dst, paths, stream, rules, values, nullptr, nullptr, src, nullptr, nullptr);
        }

        template <typename Trace, Filter velocity_filter, typename Read, typename Write, typename Current, typename Next, typename Rules, typename Values>
            requires (method == AdvectionMethod::SemiLagrangian) && detail::TransportPair<Read, Write, value_filter, Rules, Values>
        static void apply(Read src, Write dst, Current current, Next next, const Rules& rules, const Values& values, float dt, cuda::stream_ref stream) {
            const detail::FusedTrace<Trace, velocity_filter, Current, Next> paths{dt, {current, next}};
            launch<detail::AdvectionPass::Predict, Axis::X, false>(dst, paths, stream, rules, values, nullptr, nullptr, src, nullptr, nullptr);
        }

        template <typename Trace, Filter velocity_filter, typename Read, typename Write, typename Frame, bool reuse, typename Rules, typename Values>
            requires (method != AdvectionMethod::SemiLagrangian) && detail::TransportPair<Read, Write, value_filter, Rules, Values>
        static void apply(Read src, Write dst, Frame velocity, const Rules& rules, const Values& values, Workspace<typename Read::FieldType, typename Write::FieldType, reuse>& work, float dt, cuda::stream_ref stream) {
            const detail::FusedTrace<Trace, velocity_filter, Frame> paths{dt, {velocity}};
            correct(src, dst, paths, rules, values, work, stream);
        }

        template <typename Trace, Filter velocity_filter, typename Read, typename Write, typename Current, typename Next, bool reuse, typename Rules, typename Values>
            requires (method != AdvectionMethod::SemiLagrangian) && detail::TransportPair<Read, Write, value_filter, Rules, Values>
        static void apply(Read src, Write dst, Current current, Next next, const Rules& rules, const Values& values, Workspace<typename Read::FieldType, typename Write::FieldType, reuse>& work, float dt, cuda::stream_ref stream) {
            const detail::FusedTrace<Trace, velocity_filter, Current, Next> paths{dt, {current, next}};
            correct(src, dst, paths, rules, values, work, stream);
        }

        template <typename Read, typename Write, typename Backward, typename Rules, typename Values>
            requires (method == AdvectionMethod::SemiLagrangian) && detail::TransportPair<Read, Write, value_filter, Rules, Values>
        static void apply_mapped(Read src, Write dst, Backward backward, const Rules& rules, const Values& values, cuda::stream_ref stream) {
            const detail::MappedTrace<typename Write::FieldType::Domain, Backward> paths{{backward}};
            launch<detail::AdvectionPass::Predict, Axis::X, false>(dst, paths, stream, rules, values, nullptr, nullptr, src, nullptr, nullptr);
        }

        template <typename Read, typename Write, typename Backward, typename Forward, bool reuse, typename Rules, typename Values>
            requires (method != AdvectionMethod::SemiLagrangian) && detail::TransportPair<Read, Write, value_filter, Rules, Values>
        static void apply_mapped(Read src, Write dst, Backward backward, Forward forward, const Rules& rules, const Values& values, Workspace<typename Read::FieldType, typename Write::FieldType, reuse>& work, cuda::stream_ref stream) {
            const detail::MappedTrace<typename Write::FieldType::Domain, Backward, Forward> paths{{backward, forward}};
            correct(src, dst, paths, rules, values, work, stream);
        }

    private:
        template <Axis axis, typename View>
        static auto component(View view) {
            if constexpr (std::is_null_pointer_v<View>) return view;
            else if constexpr (View::FieldType::is_packed) return view;
            else if constexpr (requires { view.textures; }) {
                const auto field = component<axis>(view.field);
                return TextureSource<typename decltype(field)::FieldType>{field, view.textures[static_cast<int>(axis)]};
            } else {
                if constexpr (axis == Axis::X) return view.x;
                if constexpr (axis == Axis::Y) return view.y;
                if constexpr (axis == Axis::Z) return view.z;
            }
        }

        template <detail::AdvectionPass pass, Axis component_axis, bool store_correction, typename Write, typename Paths, typename Rules, typename Values, typename Read, typename Intermediate, typename Error>
        static void launch(Write dst, const Paths& paths, cuda::stream_ref stream, const Rules& rules, const Values& values, unsigned* prediction, unsigned* correction, Read src, Intermediate intermediate, Error error) {
            static_assert(std::same_as<typename Paths::Domain, typename Write::FieldType::Domain>);
            constexpr bool record = corrected && (pass == detail::AdvectionPass::Predict || (pass == detail::AdvectionPass::Reverse && store_correction));
            const auto plane      = [&]<Axis a>(auto target, auto source, auto temp, auto delta) {
                constexpr auto config = Block3D::config(decltype(target)::Lattice::active_box.extent);
                auto* p               = prediction;
                auto* c               = correction;
                if constexpr (corrected && std::is_void_v<typename Write::Lattice>) {
                    if constexpr (pass == detail::AdvectionPass::Reverse) {
                        p += detail::Validity<typename Intermediate::FieldType>::template offset<a>;
                        if constexpr (store_correction) c += detail::Validity<typename Write::FieldType>::template offset<a>;
                    } else {
                        p += detail::Validity<typename Write::FieldType>::template offset<a>;
                        if constexpr (pass == detail::AdvectionPass::Finish) c += detail::Validity<typename Error::FieldType>::template offset<a>;
                    }
                }
                cuda::launch(stream, config, detail::advect_field<Advection, pass, a, record, decltype(target), Paths, Rules, Values, decltype(source), decltype(temp), decltype(delta)>, target, paths, rules, values, p, c, source, temp, delta);
            };
            if constexpr (std::is_void_v<typename Write::Lattice>) {
                const auto submit = [&]<Axis a>() { plane.template operator()<a>(component<a>(dst), component<a>(src), component<a>(intermediate), component<a>(error)); };
                submit.template operator()<Axis::X>();
                submit.template operator()<Axis::Y>();
                submit.template operator()<Axis::Z>();
            } else plane.template operator()<component_axis>(dst, src, intermediate, error);
        }

        template <typename Read, typename Write, typename Paths, typename Rules, typename Values, bool reuse>
        static void correct(Read src, Write dst, const Paths& paths, const Rules& rules, const Values& values, Workspace<typename Read::FieldType, typename Write::FieldType, reuse>& work, cuda::stream_ref stream) {
            using Work           = std::remove_reference_t<decltype(work)>;
            auto* p              = reinterpret_cast<unsigned*>(work.data + Work::elements);
            auto* c              = Work::correct ? p + Work::prediction_words : nullptr;
            const auto transport = [&]<Axis axis, typename Source, typename Target>(Source source, Target target) {
                const auto prediction = [&] {
                    if constexpr (reuse) return target;
                    else return work.template view<typename Target::FieldType>(0);
                }();
                launch<detail::AdvectionPass::Predict, axis, false>(prediction, paths, stream, rules, values, p, c, source, nullptr, nullptr);
                if constexpr (!Work::correct) {
                    launch<detail::AdvectionPass::Reverse, axis, false>(target, paths, stream, rules, nullptr, p, c, source, prediction, nullptr);
                } else {
                    const auto correction = work.template view<typename Source::FieldType>(Work::prediction_count);
                    launch<detail::AdvectionPass::Reverse, axis, true>(correction, paths, stream, rules, nullptr, p, c, source, prediction, nullptr);
                    launch<detail::AdvectionPass::Finish, axis, false>(target, paths, stream, rules, nullptr, p, c, source, prediction, correction);
                }
            };
            if constexpr (Work::split) {
                transport.template operator()<Axis::X>(component<Axis::X>(src), dst.x);
                transport.template operator()<Axis::Y>(component<Axis::Y>(src), dst.y);
                transport.template operator()<Axis::Z>(component<Axis::Z>(src), dst.z);
            } else transport.template operator()<Axis::X>(src, dst);
        }
    };
}
#endif
