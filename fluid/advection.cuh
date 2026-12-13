#ifndef PYRO_FLUID_ADVECTION_CUH
#define PYRO_FLUID_ADVECTION_CUH
#include "advection_boundary.cuh"
#include <algorithm>
#include <concepts>
#include <cstddef>
#include <cuda/std/array>
#include <cuda/std/bit>
#include <cuda/std/tuple>
#include <cuda/stream>
#include <cuda_runtime.h>
#include <type_traits>

namespace pyro {
    enum struct AdvectionMethod : unsigned char { SemiLagrangian, MacCormack, BFECC };
    enum struct Limiter : unsigned char { None, Clamp, Revert };

    template <TrajectoryTexture Field>
    struct TextureSource {
        using FieldType = Field;
        using Sampler = TextureSampler<Field, Field::periodic == PeriodicAxes::XYZ ? TextureAddress::Wrap : TextureAddress::Ghost>;
        typename Field::ReadView field;
        std::conditional_t<Sampler::planar, cuda::std::array<cudaTextureObject_t, 3>, cudaTextureObject_t> textures;
    };

    namespace detail {
        template <typename Read, typename Write, Filter filter, PeriodicAxes axes = PeriodicAxes::XYZ>
        concept TransportPair = SameGrid<Read, Write> && (Read::FieldType::periodic == axes)
                             && std::same_as<typename Read::FieldType::Value, typename Write::FieldType::Value>
                             && (std::same_as<Read, typename Read::FieldType::ReadView>
                                 || (filter == Filter::Trilinear && std::same_as<Read, TextureSource<typename Read::FieldType>>));

        template <typename Read, typename Write, Filter filter, typename Rules, typename Values>
        concept BoundedPair = (Rules::periodic != PeriodicAxes::XYZ) && TransportPair<Read, Write, filter, Rules::periodic>
                           && std::same_as<Rules, AdvectionBoundary<Rules::periodic, Rules::transports_velocity>>
                           && (!Rules::transports_velocity || std::same_as<typename Read::FieldType::Value, float3>)
                           && (std::same_as<Values, BoundaryValues<typename Read::FieldType::Value>> || std::same_as<Values, AdvectionValues<typename Read::FieldType::Value>>);

        template <typename Lattice>
        concept LinearPrediction = (Lattice::layout != Storage::Array) && (std::same_as<typename Lattice::Format, FP32>
                                || std::same_as<typename Lattice::Format, FP32x2> || std::same_as<typename Lattice::Format, FP32x4>);

        template <typename Source, typename Target>
        inline constexpr bool same_site = [] {
            if constexpr (requires { Source::vector_layout; Target::vector_layout; }) return Source::vector_layout == Target::vector_layout;
            else if constexpr (requires { Source::location; Target::location; }) return Source::location == Target::location;
            else return false;
        }();

        template <typename Trace, Filter filter, typename... Frames>
        struct FusedTrace {
            using Domain = typename Trace::Domain;
            float dt;
            cuda::std::tuple<Frames...> frames;

            template <TraceDirection direction, Location site, typename Rules>
            __device__ auto at(int3 index, const Rules& rules) const {
                const auto trace = [&](const auto&... bc) {
                    if constexpr (sizeof...(Frames) == 1) return Trace::template trace_at<direction, site, filter>(index, dt, bc..., cuda::std::get<0>(frames));
                    else return Trace::template trace_at<direction, site, filter>(index, dt, bc..., cuda::std::get<0>(frames), cuda::std::get<1>(frames));
                };
                if constexpr (std::is_null_pointer_v<Rules>) return TraceResult{trace(), 0.f};
                else return trace(rules);
            }
        };

        template <typename GridType, typename... Maps>
        struct MappedTrace {
            using Domain = GridType;
            cuda::std::tuple<Maps...> maps;

            template <TraceDirection direction, Location site, typename Rules>
            __device__ auto at(int3 index, const Rules& rules) const {
                const auto& group = cuda::std::get<direction == TraceDirection::Backward ? 0 : 1>(maps);
                const auto& view = [&]() -> const auto& {
                    if constexpr (requires { typename std::remove_cvref_t<decltype(group)>::Lattice; } || requires { typename std::remove_cvref_t<decltype(group)>::value_type; }) return group;
                    else if constexpr (site == Location::FaceX || site == Location::EdgeX) return cuda::std::get<0>(group);
                    else if constexpr (site == Location::FaceY || site == Location::EdgeY) return cuda::std::get<1>(group);
                    else return cuda::std::get<2>(group);
                }();
                using View = std::remove_cvref_t<decltype(view)>;
                if constexpr (!std::is_null_pointer_v<Rules>) {
                    static_assert(EventMap<View, Domain, Rules::periodic, false> && View::Lattice::location == site);
                    return TraceResult::unpack<Domain, direction>(view.load(index));
                } else if constexpr (requires { typename View::value_type; }) {
                    static_assert(TraceMap<View, Domain, false>);
                    static_assert(View::value_type::Lattice::location == site);
                    return TraceResult{{view[0].load(index), view[1].load(index), view[2].load(index)}, 0.f};
                } else {
                    static_assert(TraceMap<View, Domain, false> && View::Lattice::location == site);
                    const auto p = view.load(index);
                    return TraceResult{{p.x, p.y, p.z}, 0.f};
                }
            }
        };

        template <typename Field>
        struct Validity {
            using Lattice = typename Field::ReadView::Lattice;
            static constexpr auto n = Lattice::active_box.extent;
            static constexpr std::size_t words = static_cast<std::size_t>((n.x + 31) / 32) * n.y * n.z;
            static constexpr std::size_t elements = Lattice::active_box.size() * (std::same_as<typename Field::Value, float3> ? 3 : 1);

            template <Axis>
            static constexpr std::size_t offset = 0;

            __device__ static int word(int3 i) {
                return (i.x >> 5) + ((n.x + 31) / 32) * (i.y + n.y * i.z);
            }

            __device__ static bool test(const unsigned* bits, int3 i) { return (bits[word(i)] & (1u << (i.x & 31))) != 0; }
        };

        template <typename Field>
            requires std::is_void_v<typename Field::ReadView::Lattice>
        struct Validity<Field> {
            using X = Validity<typename Field::X>;
            using Y = Validity<typename Field::Y>;
            using Z = Validity<typename Field::Z>;
            static constexpr std::size_t words = X::words + Y::words + Z::words;
            static constexpr std::size_t elements = X::elements + Y::elements + Z::elements;
            static constexpr std::size_t plane_words = std::max({X::words, Y::words, Z::words});
            static constexpr std::size_t plane_elements = std::max({X::elements, Y::elements, Z::elements});

            template <Axis axis>
            static constexpr std::size_t offset = axis == Axis::X ? 0 : axis == Axis::Y ? X::words : X::words + Y::words;
        };

        enum struct AdvectionPass : unsigned char { Predict, Reverse, Finish };
        inline constexpr dim3 advection_threads{32, 4, 2};

        template <typename Scheme, AdvectionPass pass, Axis axis, bool record, typename Write, typename Paths, typename... Inputs>
        __global__ void advect_field(Write dst, Paths paths, Inputs... inputs) {
            constexpr auto n = Write::Lattice::active_box.extent;
            constexpr auto block = advection_threads;
            const int i = blockIdx.x * block.x + threadIdx.x;
            const int j = blockIdx.y * block.y + threadIdx.y;
            const int k = blockIdx.z * block.z + threadIdx.z;
            if constexpr (n.y % block.y != 0) if (j >= n.y) return;
            if constexpr (n.z % block.z != 0) if (k >= n.z) return;
            const int3 index{i, j, k};
            const auto apply = [&](const auto& rules, const auto& values, unsigned* prediction, unsigned* correction, const auto&... fields) {
                bool valid = n.x % block.x == 0 || i < n.x;
                if (valid) {
                    auto value = Scheme::template at<pass, axis, Write>(index, paths, rules, values, prediction, correction, valid, fields...);
                    if constexpr (Write::FieldType::periodic != PeriodicAxes::XYZ) value = rules.template constrain<axis, typename Write::Lattice>(index, value);
                    dst.store(index, value);
                }
                if constexpr (record) {
                    const unsigned bits = __ballot_sync(0xffffffffu, valid);
                    if (!threadIdx.x) {
                        auto* output = pass == AdvectionPass::Predict ? prediction : correction;
                        output[Validity<typename Write::FieldType>::word(index)] = bits;
                    }
                }
            };
            if constexpr (Write::FieldType::periodic == PeriodicAxes::XYZ) apply(nullptr, nullptr, nullptr, nullptr, inputs...);
            else apply(inputs...);
        }
    }

    template <AdvectionMethod method, typename Source, typename Target, bool reuse_target = false>
        requires (!reuse_target || (method == AdvectionMethod::BFECC
                 && (detail::LinearPrediction<typename Target::WriteView::Lattice> || detail::LinearPrediction<typename Target::X>)))
    struct AdvectionWorkspace {
        using Domain = typename Source::Domain;
        using Value = typename Source::Value;
        using Format = std::conditional_t<std::same_as<Value, float2>, FP32x2, std::conditional_t<std::same_as<Value, float4>, FP32x4, FP32>>;
        using Element = typename Format::Element;

        static constexpr bool split = std::is_void_v<typename Source::ReadView::Lattice> && std::is_void_v<typename Target::ReadView::Lattice>;
        static constexpr bool periodic = Source::periodic == PeriodicAxes::XYZ;
        static constexpr bool predict = method != AdvectionMethod::SemiLagrangian;
        static constexpr bool correct = predict && (method == AdvectionMethod::BFECC || !detail::same_site<Source, Target>);

        template <typename Layout, bool mask>
        static constexpr std::size_t count() {
            using Size = detail::Validity<Layout>;
            if constexpr (split) return mask ? Size::plane_words : Size::plane_elements;
            else return mask ? Size::words : Size::elements;
        }

        static constexpr std::size_t prediction_count = predict && !reuse_target ? count<Target, false>() : 0;
        static constexpr std::size_t elements = prediction_count + (correct ? count<Source, false>() : 0);
        static constexpr std::size_t prediction_words = predict && !periodic ? count<Target, true>() : 0;
        static constexpr std::size_t correction_words = correct && !periodic ? count<Source, true>() : 0;
        static constexpr std::size_t byte_count = elements * sizeof(Element) + (prediction_words + correction_words) * sizeof(unsigned);

        Element* data;

        explicit AdvectionWorkspace(std::byte* storage) requires (predict) : data(reinterpret_cast<Element*>(storage)) {}

        template <typename Layout>
        auto view(std::size_t offset) const {
            auto base = data + offset;
            if constexpr (std::same_as<Value, float3> && !split) {
                using Temp = VectorField<Domain, FP32, Layout::vector_layout, Storage::Linear, Source::periodic>;
                constexpr auto x = Temp::X::active_box.size();
                constexpr auto y = Temp::Y::active_box.size();
                return typename Temp::WriteView{{{base}}, {{base + x}}, {{base + x + y}}};
            } else {
                using Temp = Field<Domain, Format, Layout::location, Storage::Linear, Source::periodic>;
                return typename Temp::WriteView{{base}};
            }
        }
    };

    template <AdvectionMethod method, Filter value_filter, Limiter limiter = Limiter::None, int transfer_order = 2>
        requires (transfer_order == 2 || transfer_order == 4)
    struct Advection {
        static constexpr bool corrected = method != AdvectionMethod::SemiLagrangian;

        template <typename Source, typename Target, bool reuse_target = false>
        using Workspace = AdvectionWorkspace<method, Source, Target, reuse_target>;

        template <typename Read>
        __device__ static auto sample(Read src, float3 point) {
            if constexpr (requires { src.textures; }) {
                static_assert(value_filter == Filter::Trilinear);
                return Read::Sampler::sample(src.textures, point);
            } else return Sampler<value_filter>::sample_periodic(src, point);
        }

        template <Axis axis = Axis::X, bool use_linear = false, typename Read, typename T, typename Rules = std::nullptr_t>
        __device__ static T limit(Read src, float3 point, T candidate, const Rules& rules = nullptr) {
            if constexpr (limiter == Limiter::None) return candidate;
            else {
                const auto field = [&] {
                    if constexpr (requires { src.field; }) return src.field;
                    else return src;
                }();
                constexpr bool linear = use_linear || limiter == Limiter::Revert;
                const auto bounds = Sampler<Filter::Trilinear>::template neighborhood<linear, axis>(field, point, rules);
                constexpr int channels = sizeof(T) / sizeof(float);
                constexpr int width = sizeof(typename Read::FieldType::Value) / sizeof(float);
                constexpr int first = channels == width ? 0 : static_cast<int>(axis);
                using Samples = cuda::std::array<float, width>;
                const auto low = cuda::std::bit_cast<Samples>(bounds.minimum);
                const auto high = cuda::std::bit_cast<Samples>(bounds.maximum);
                const auto base = cuda::std::bit_cast<Samples>(bounds.linear);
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

        template <Axis component = Axis::X, typename Read, typename Rules>
        __device__ static auto sample(Read src, float3 point, const Rules& rules) {
            if constexpr (std::is_null_pointer_v<Rules> || requires { src.textures; }) return sample(src, point);
            else if constexpr (std::is_void_v<typename Read::Lattice>) {
                return float3{rules.template sample<value_filter, Axis::X>(src.x, point),
                              rules.template sample<value_filter, Axis::Y>(src.y, point),
                              rules.template sample<value_filter, Axis::Z>(src.z, point)};
            } else return rules.template sample<value_filter, component>(src, point);
        }

        template <detail::AdvectionPass pass, Axis axis, typename Write, typename Paths, typename Rules, typename Values, typename Read,
                  typename Intermediate = std::nullptr_t, typename Error = std::nullptr_t>
        __device__ static auto at(int3 index, const Paths& paths, const Rules& rules, const Values& values, const unsigned* prediction,
                                  const unsigned* correction, bool& valid, Read src, Intermediate intermediate = nullptr, Error error = nullptr) {
            using Lattice = typename Write::Lattice;
            using Value = typename Write::FieldType::Value;
            constexpr auto site = Lattice::location;
            constexpr bool periodic = std::is_null_pointer_v<Rules>;
            constexpr int channels = sizeof(Value) / sizeof(float);
            using Components = cuda::std::array<float, channels>;
            const auto select = [](auto result) {
                if constexpr (std::same_as<decltype(result), Value>) return result;
                else return FieldAxis<Lattice, axis>::component(result);
            };
            const auto read_valid = [&]<bool transfer>(auto field, float3 point, const unsigned* mask, const auto& boundary) {
                using View = decltype(field);
                using Field = typename View::FieldType;
                const auto gather = [&]<Axis a>(auto plane) {
                    using Plane = typename decltype(plane)::FieldType;
                    constexpr auto offset = detail::Validity<Field>::template offset<a>;
                    const auto inspect = [&](int3 i) { valid &= detail::Validity<Plane>::test(mask + offset, i); };
                    if constexpr (transfer) {
                        constexpr auto source = decltype(plane)::Lattice::location;
                        return Transfer<transfer_order>::template stencil<source, site>(index, [&](int3 i) {
                            return boundary.template load<a>(plane, i, inspect);
                        });
                    } else return boundary.template sample<value_filter, a>(plane, point, inspect);
                };
                if constexpr (std::is_void_v<typename View::Lattice>) {
                    return float3{gather.template operator()<Axis::X>(field.x), gather.template operator()<Axis::Y>(field.y), gather.template operator()<Axis::Z>(field.z)};
                } else return gather.template operator()<axis>(field);
            };

            if constexpr (pass == detail::AdvectionPass::Predict) {
                const auto trace = paths.template at<TraceDirection::Backward, site>(index, rules);
                if constexpr (!periodic) {
                    valid = trace.event == TraceEvent::Interior;
                    if (trace.event == TraceEvent::Inflow) {
                        if constexpr (requires { values.current; }) return select(values.at(trace.axis, trace.side, trace.time));
                        else return select(values.at(trace.axis, trace.side));
                    }
                }
                if constexpr (!corrected && limiter != Limiter::None && value_filter == Filter::Trilinear && !requires { src.textures; }) {
                    return limit<axis, true>(src, trace.point, Value{}, rules);
                } else {
                    const auto value = select(sample<axis>(src, trace.point, rules));
                    if constexpr (corrected) if (valid) return value;
                    return limit<axis>(src, trace.point, value, rules);
                }
            } else if constexpr (pass == detail::AdvectionPass::Reverse) {
                constexpr bool same = method == AdvectionMethod::MacCormack && detail::same_site<typename Read::FieldType, typename Intermediate::FieldType>;
                if constexpr (!periodic && same) if (!detail::Validity<typename Write::FieldType>::test(prediction, index)) return intermediate.load(index);
                const auto trace = paths.template at<TraceDirection::Forward, site>(index, rules);
                const auto back = [&] {
                    if constexpr (periodic) return select(sample(intermediate, trace.point));
                    else {
                        valid = trace.event == TraceEvent::Interior;
                        if (!valid) return Value{};
                        return select(read_valid.template operator()<false>(intermediate, trace.point, prediction, rules));
                    }
                }();
                const auto original = [&] {
                    if constexpr (requires { src.field; }) return src.field.load(index);
                    else return src.load(index);
                }();
                const auto old = cuda::std::bit_cast<Components>(original);
                const auto reverse = cuda::std::bit_cast<Components>(back);
                Components delta;
                #pragma unroll
                for (int c = 0; c < channels; ++c) delta[c] = .5f * (old[c] - reverse[c]);
                if constexpr (method == AdvectionMethod::BFECC) {
                    #pragma unroll
                    for (int c = 0; c < channels; ++c) delta[c] += old[c];
                    return cuda::std::bit_cast<Value>(delta);
                } else if constexpr (same) {
                    auto result = cuda::std::bit_cast<Components>(intermediate.load(index));
                    if (valid) {
                        #pragma unroll
                        for (int c = 0; c < channels; ++c) result[c] += delta[c];
                    }
                    const auto value = cuda::std::bit_cast<Value>(result);
                    if constexpr (limiter == Limiter::None) return value;
                    else return limit<axis>(src, paths.template at<TraceDirection::Backward, site>(index, rules).point, value, rules);
                } else return cuda::std::bit_cast<Value>(delta);
            } else {
                if constexpr (!periodic) if (!detail::Validity<typename Write::FieldType>::test(prediction, index)) return intermediate.load(index);
                if constexpr (method == AdvectionMethod::BFECC) {
                    const auto point = paths.template at<TraceDirection::Backward, site>(index, rules).point;
                    if constexpr (periodic) return limit<axis>(src, point, select(sample(error, point)));
                    else {
                        const auto value = select(read_valid.template operator()<false>(error, point, correction, rules));
                        return limit<axis>(src, point, valid ? value : intermediate.load(index), rules);
                    }
                } else {
                    const auto delta = [&] {
                        if constexpr (!periodic) return read_valid.template operator()<true>(error, {}, correction, rules);
                        else if constexpr (std::is_void_v<typename Error::Lattice>) {
                            const cuda::std::array<Boundary<float>, 3> periodic_rules{};
                            const cuda::std::array<BoundaryValues<float>, 3> zero{};
                            return Transfer<transfer_order>::template at<site>(error, index, periodic_rules, zero);
                        } else return Transfer<transfer_order>::template at<site>(error, index, Boundary<Value>{}, BoundaryValues<Value>{});
                    }();
                    const auto offset = cuda::std::bit_cast<Components>(delta);
                    auto result = cuda::std::bit_cast<Components>(intermediate.load(index));
                    if (valid) {
                        #pragma unroll
                        for (int c = 0; c < channels; ++c) result[c] += offset[c];
                    }
                    const auto value = cuda::std::bit_cast<Value>(result);
                    if constexpr (limiter == Limiter::None) return value;
                    else return limit<axis>(src, paths.template at<TraceDirection::Backward, site>(index, rules).point, value, rules);
                }
            }
        }

        template <typename Trace, Filter velocity_filter, typename Read, typename Write, typename Frame>
            requires (method == AdvectionMethod::SemiLagrangian) && detail::TransportPair<Read, Write, value_filter>
        static void apply(Read src, Write dst, Frame velocity, float dt, cuda::stream_ref stream) {
            const detail::FusedTrace<Trace, velocity_filter, Frame> paths{dt, {velocity}};
            launch<detail::AdvectionPass::Predict>(dst, paths, stream, nullptr, nullptr, nullptr, nullptr, src);
        }

        template <typename Trace, Filter velocity_filter, typename Read, typename Write, typename Current, typename Next>
            requires (method == AdvectionMethod::SemiLagrangian) && detail::TransportPair<Read, Write, value_filter>
        static void apply(Read src, Write dst, Current current, Next next, float dt, cuda::stream_ref stream) {
            const detail::FusedTrace<Trace, velocity_filter, Current, Next> paths{dt, {current, next}};
            launch<detail::AdvectionPass::Predict>(dst, paths, stream, nullptr, nullptr, nullptr, nullptr, src);
        }

        template <typename Trace, Filter velocity_filter, typename Read, typename Write, typename Frame, bool reuse>
            requires (method != AdvectionMethod::SemiLagrangian) && detail::TransportPair<Read, Write, value_filter>
        static void apply(Read src, Write dst, Frame velocity, Workspace<typename Read::FieldType, typename Write::FieldType, reuse>& work, float dt, cuda::stream_ref stream) {
            const detail::FusedTrace<Trace, velocity_filter, Frame> paths{dt, {velocity}};
            correct(src, dst, paths, nullptr, nullptr, work, stream);
        }

        template <typename Trace, Filter velocity_filter, typename Read, typename Write, typename Current, typename Next, bool reuse>
            requires (method != AdvectionMethod::SemiLagrangian) && detail::TransportPair<Read, Write, value_filter>
        static void apply(Read src, Write dst, Current current, Next next, Workspace<typename Read::FieldType, typename Write::FieldType, reuse>& work, float dt, cuda::stream_ref stream) {
            const detail::FusedTrace<Trace, velocity_filter, Current, Next> paths{dt, {current, next}};
            correct(src, dst, paths, nullptr, nullptr, work, stream);
        }

        template <typename Read, typename Write, typename Backward>
            requires (method == AdvectionMethod::SemiLagrangian) && detail::TransportPair<Read, Write, value_filter>
        static void apply_mapped(Read src, Write dst, Backward backward, cuda::stream_ref stream) {
            const detail::MappedTrace<typename Write::FieldType::Domain, Backward> paths{{backward}};
            launch<detail::AdvectionPass::Predict>(dst, paths, stream, nullptr, nullptr, nullptr, nullptr, src);
        }

        template <typename Read, typename Write, typename Backward, typename Forward, bool reuse>
            requires (method != AdvectionMethod::SemiLagrangian) && detail::TransportPair<Read, Write, value_filter>
        static void apply_mapped(Read src, Write dst, Backward backward, Forward forward, Workspace<typename Read::FieldType, typename Write::FieldType, reuse>& work, cuda::stream_ref stream) {
            const detail::MappedTrace<typename Write::FieldType::Domain, Backward, Forward> paths{{backward, forward}};
            correct(src, dst, paths, nullptr, nullptr, work, stream);
        }

        template <typename Trace, Filter velocity_filter, typename Read, typename Write, typename Frame, typename Rules, typename Values>
            requires (method == AdvectionMethod::SemiLagrangian) && detail::BoundedPair<Read, Write, value_filter, Rules, Values>
        static void apply(Read src, Write dst, Frame velocity, const Rules& rules, const Values& values, float dt, cuda::stream_ref stream) {
            const detail::FusedTrace<Trace, velocity_filter, Frame> paths{dt, {velocity}};
            launch<detail::AdvectionPass::Predict>(dst, paths, stream, rules, values, nullptr, nullptr, src);
        }

        template <typename Trace, Filter velocity_filter, typename Read, typename Write, typename Current, typename Next, typename Rules, typename Values>
            requires (method == AdvectionMethod::SemiLagrangian) && detail::BoundedPair<Read, Write, value_filter, Rules, Values>
        static void apply(Read src, Write dst, Current current, Next next, const Rules& rules, const Values& values, float dt, cuda::stream_ref stream) {
            const detail::FusedTrace<Trace, velocity_filter, Current, Next> paths{dt, {current, next}};
            launch<detail::AdvectionPass::Predict>(dst, paths, stream, rules, values, nullptr, nullptr, src);
        }

        template <typename Trace, Filter velocity_filter, typename Read, typename Write, typename Frame, bool reuse, typename Rules, typename Values>
            requires (method != AdvectionMethod::SemiLagrangian) && detail::BoundedPair<Read, Write, value_filter, Rules, Values>
        static void apply(Read src, Write dst, Frame velocity, const Rules& rules, const Values& values, Workspace<typename Read::FieldType, typename Write::FieldType, reuse>& work, float dt, cuda::stream_ref stream) {
            const detail::FusedTrace<Trace, velocity_filter, Frame> paths{dt, {velocity}};
            correct(src, dst, paths, rules, values, work, stream);
        }

        template <typename Trace, Filter velocity_filter, typename Read, typename Write, typename Current, typename Next, bool reuse, typename Rules, typename Values>
            requires (method != AdvectionMethod::SemiLagrangian) && detail::BoundedPair<Read, Write, value_filter, Rules, Values>
        static void apply(Read src, Write dst, Current current, Next next, const Rules& rules, const Values& values, Workspace<typename Read::FieldType, typename Write::FieldType, reuse>& work, float dt, cuda::stream_ref stream) {
            const detail::FusedTrace<Trace, velocity_filter, Current, Next> paths{dt, {current, next}};
            correct(src, dst, paths, rules, values, work, stream);
        }

        template <typename Read, typename Write, typename Backward, typename Rules, typename Values>
            requires (method == AdvectionMethod::SemiLagrangian) && detail::BoundedPair<Read, Write, value_filter, Rules, Values>
        static void apply_mapped(Read src, Write dst, Backward backward, const Rules& rules, const Values& values, cuda::stream_ref stream) {
            const detail::MappedTrace<typename Write::FieldType::Domain, Backward> paths{{backward}};
            launch<detail::AdvectionPass::Predict>(dst, paths, stream, rules, values, nullptr, nullptr, src);
        }

        template <typename Read, typename Write, typename Backward, typename Forward, bool reuse, typename Rules, typename Values>
            requires (method != AdvectionMethod::SemiLagrangian) && detail::BoundedPair<Read, Write, value_filter, Rules, Values>
        static void apply_mapped(Read src, Write dst, Backward backward, Forward forward, const Rules& rules, const Values& values, Workspace<typename Read::FieldType, typename Write::FieldType, reuse>& work, cuda::stream_ref stream) {
            const detail::MappedTrace<typename Write::FieldType::Domain, Backward, Forward> paths{{backward, forward}};
            correct(src, dst, paths, rules, values, work, stream);
        }

    private:
        template <Axis axis, typename View>
        static auto component(View view) {
            if constexpr (std::is_null_pointer_v<View> || requires { typename View::FieldType::Packed; }) return view;
            else if constexpr (requires { view.textures; }) {
                const auto field = component<axis>(view.field);
                return TextureSource<typename decltype(field)::FieldType>{field, view.textures[static_cast<int>(axis)]};
            } else {
                if constexpr (axis == Axis::X) return view.x;
                if constexpr (axis == Axis::Y) return view.y;
                if constexpr (axis == Axis::Z) return view.z;
            }
        }

        template <detail::AdvectionPass pass, Axis component_axis = Axis::X, bool store_correction = false, typename Write, typename Paths, typename Rules,
                  typename Values, typename Read, typename Intermediate = std::nullptr_t, typename Error = std::nullptr_t>
        static void launch(Write dst, const Paths& paths, cuda::stream_ref stream, const Rules& rules, const Values& values,
                           unsigned* prediction, unsigned* correction, Read src, Intermediate intermediate = nullptr, Error error = nullptr) {
            static_assert(std::same_as<typename Paths::Domain, typename Write::FieldType::Domain>);
            constexpr bool periodic = std::is_null_pointer_v<Rules>;
            constexpr bool record = !periodic && corrected && (pass == detail::AdvectionPass::Predict
                                 || (pass == detail::AdvectionPass::Reverse && store_correction));
            using Scheme = std::conditional_t<periodic && pass == detail::AdvectionPass::Predict && corrected,
                                             Advection<AdvectionMethod::SemiLagrangian, value_filter>, Advection>;
            const auto plane = [&]<Axis a>(auto target, auto source, auto temp, auto delta) {
                constexpr auto n = decltype(target)::Lattice::active_box.extent;
                constexpr auto block = detail::advection_threads;
                constexpr dim3 blocks{(n.x + block.x - 1) / block.x, (n.y + block.y - 1) / block.y, (n.z + block.z - 1) / block.z};
                const auto dispatch = [&](const auto&... fields) {
                    if constexpr (periodic) {
                        detail::advect_field<Scheme, pass, a, false><<<blocks, block, 0, stream.get()>>>(target, paths, fields...);
                    } else {
                        auto* p = prediction;
                        auto* c = correction;
                        if constexpr (corrected && std::is_void_v<typename Write::Lattice>) {
                            if constexpr (pass == detail::AdvectionPass::Reverse) {
                                p += detail::Validity<typename Intermediate::FieldType>::template offset<a>;
                                c += detail::Validity<typename Write::FieldType>::template offset<a>;
                            } else {
                                p += detail::Validity<typename Write::FieldType>::template offset<a>;
                                if constexpr (pass == detail::AdvectionPass::Finish) c += detail::Validity<typename Error::FieldType>::template offset<a>;
                            }
                        }
                        detail::advect_field<Scheme, pass, a, record><<<blocks, block, 0, stream.get()>>>(target, paths, rules, values, p, c, fields...);
                    }
                };
                if constexpr (pass == detail::AdvectionPass::Predict) dispatch(source);
                else if constexpr (pass == detail::AdvectionPass::Reverse) dispatch(source, temp);
                else dispatch(source, temp, delta);
            };
            if constexpr (std::is_void_v<typename Write::Lattice>) {
                const auto submit = [&]<Axis a>() {
                    plane.template operator()<a>(component<a>(dst), component<a>(src), component<a>(intermediate), component<a>(error));
                };
                submit.template operator()<Axis::X>();
                submit.template operator()<Axis::Y>();
                submit.template operator()<Axis::Z>();
            } else plane.template operator()<component_axis>(dst, src, intermediate, error);
        }

        template <typename Read, typename Write, typename Paths, typename Rules, typename Values, bool reuse>
        static void correct(Read src, Write dst, const Paths& paths, const Rules& rules, const Values& values,
                            Workspace<typename Read::FieldType, typename Write::FieldType, reuse>& work, cuda::stream_ref stream) {
            using Work = std::remove_reference_t<decltype(work)>;
            unsigned* p = nullptr;
            unsigned* c = nullptr;
            if constexpr (!Work::periodic) {
                p = reinterpret_cast<unsigned*>(work.data + Work::elements);
                if constexpr (Work::correct) c = p + Work::prediction_words;
            }
            const auto transport = [&]<Axis axis>(auto source, auto target) {
                using Source = typename decltype(source)::FieldType;
                using Target = typename decltype(target)::FieldType;
                const auto prediction = [&] {
                    if constexpr (reuse) return target;
                    else return work.template view<Target>(0);
                }();
                launch<detail::AdvectionPass::Predict, axis>(prediction, paths, stream, rules, values, p, c, source);
                if constexpr (!Work::correct) {
                    launch<detail::AdvectionPass::Reverse, axis>(target, paths, stream, rules, nullptr, p, c, source, prediction);
                } else {
                    const auto correction = work.template view<Source>(Work::prediction_count);
                    launch<detail::AdvectionPass::Reverse, axis, true>(correction, paths, stream, rules, nullptr, p, c, source, prediction);
                    launch<detail::AdvectionPass::Finish, axis>(target, paths, stream, rules, nullptr, p, c, source, prediction, correction);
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
