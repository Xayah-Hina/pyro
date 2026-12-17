#ifndef PYRO_FLUID_DIAGNOSTICS_CUH
#define PYRO_FLUID_DIAGNOSTICS_CUH
#include "../core/reduction.cuh"
#include "flux.cuh"
#include "projection.cuh"
#include <concepts>
#include <cstddef>
#include <cuda/buffer>
#include <cuda/memory_pool>
#include <cuda/std/array>
#include <cuda/std/bit>
#include <cuda/std/cmath>
#include <cuda/std/limits>
#include <cuda/stream>
#include <type_traits>

namespace pyro {
    template <typename T>
    struct FieldStatistics {
        T minimum, maximum, sum, mean, mean_absolute, rms, maximum_absolute, integral;
    };

    template <typename T>
    struct Norms {
        T mean, mean_absolute, rms, l1, l2, linf;
    };

    template <typename T>
    struct ErrorStatistics {
        Norms<T> error, reference;
    };

    template <typename T>
    struct DivergenceStatistics {
        Norms<T> divergence, constraint;
    };

    template <typename T>
    struct ProjectionStatistics {
        Norms<T> rhs, residual, constraint, discrepancy;
    };

    template <typename T>
    struct CellConsistency {
        Norms<T> face_constraint, reconstructed_constraint;
        cuda::std::array<Norms<T>, 3> face_difference;
    };

    template <typename T>
    struct EnergyStatistics {
        cuda::std::array<T, 3> component;
        T total;
    };

    template <typename T>
    struct VorticityStatistics {
        cuda::std::array<T, 3> rms, maximum_absolute;
        T squared_integral, enstrophy;
    };

    template <typename T>
    struct CourantStatistics {
        cuda::std::array<T, 3> axis;
        T maximum, sum, outflow, maximum_speed;
    };

    template <typename T>
    struct SmokeStatistics {
        T minimum, maximum, integral;
        cuda::std::array<T, 3> centroid;
        T temperature_minimum, temperature_maximum, temperature_integral;
    };

    template <typename Sample>
        requires std::is_trivially_copyable_v<Sample>
    struct DiagnosticBatch {
        cuda::buffer<Sample, cuda::mr::device_accessible> device;

        DiagnosticBatch(std::size_t count, cuda::stream_ref stream, cuda::device_memory_pool& pool)
            : device(cuda::make_buffer<Sample>(stream, pool.as_ref(), count, cuda::no_init)) {}

        [[nodiscard]] cudaError_t copy_async(Sample* host, cuda::stream_ref stream) const { return cudaMemcpyAsync(host, device.data(), device.size() * sizeof(Sample), cudaMemcpyDeviceToHost, stream.get()); }

        [[nodiscard]] cudaError_t copy_async(Sample* host, std::size_t first, std::size_t count, cuda::stream_ref stream) const { return cudaMemcpyAsync(host, device.data() + first, count * sizeof(Sample), cudaMemcpyDeviceToHost, stream.get()); }
    };

    namespace detail {
        template <typename View, typename Domain>
        concept DiagnosticScalar = FieldView<View, false> && std::same_as<typename View::FieldType::Domain, Domain> && std::same_as<typename View::FieldType::Value, float> && (View::Lattice::location == Location::Cell);

        template <typename View, typename Domain>
        concept DiagnosticView = FieldView<View, false> && OnGrid<View, Domain, PeriodicAxes::XYZ>;

        template <typename View, typename Domain>
        concept DiagnosticVector = DiagnosticView<View, Domain> && std::same_as<typename View::FieldType::Value, float3>;

        template <typename View, typename Domain>
        concept DiagnosticFaces = DiagnosticVector<View, Domain> && (View::FieldType::vector_layout == VectorLayout::MAC);

        template <typename View, typename Domain>
        concept DiagnosticTarget = std::is_null_pointer_v<View> || (DiagnosticView<View, Domain> && (View::FieldType::location == Location::Cell) && std::same_as<typename View::FieldType::Value, float>);

        template <typename View, typename Reference, typename Domain>
        concept ReferenceField = DiagnosticView<Reference, Domain> && std::same_as<typename Reference::FieldType::Value, typename View::FieldType::Value> && same_site<typename View::FieldType, typename Reference::FieldType>;

        template <typename View>
        inline constexpr int channel_count = sizeof(typename View::FieldType::Value) / sizeof(float);

        template <typename View, typename Result>
        using ChannelResults = std::conditional_t<channel_count<View> == 1, Result, cuda::std::array<Result, channel_count<View>>>;
    }

    template <typename Domain, typename T, int threads, unsigned block_limit>
        requires (std::same_as<T, float> || std::same_as<T, double>)
    struct Diagnostics {
        static constexpr unsigned count = Domain::template index_box<Location::Cell>(PeriodicAxes::None).size();

        Diagnostics(cuda::stream_ref stream, cuda::device_memory_pool& pool)
            : stream(stream),
              scratch(stream, pool.as_ref()) {
            if constexpr (scratch_bytes > 0) scratch = cuda::make_buffer<std::byte>(stream, pool.as_ref(), scratch_bytes, cuda::no_init);
        }

        template <detail::DiagnosticScalar<Domain> Smoke, detail::DiagnosticScalar<Domain> Heat>
            requires (Smoke::FieldType::periodic == Heat::FieldType::periodic)
        void smoke(Smoke field, Heat temperature, SmokeStatistics<T>* output) {
            Reduce::template apply<false>(SmokeReduction<Smoke, Heat>{field, temperature}, output, scratch.data(), stream, nullptr);
        }

        template <typename View>
            requires detail::DiagnosticView<View, Domain> || detail::DiagnosticScalar<View, Domain>
        void statistics(View field, detail::ChannelResults<View, FieldStatistics<T>>* output) {
            Reduce::template apply<false>(Statistics<View>{field}, output, scratch.data(), stream, nullptr);
        }

        template <typename View, typename Reference>
            requires detail::DiagnosticView<View, Domain> && (!requires { typename Reference::FieldType; } || detail::ReferenceField<View, Reference, Domain>)
        void error(View field, Reference reference, detail::ChannelResults<View, ErrorStatistics<T>>* output) {
            Reduce::template apply<false>(Error<View, Reference>{field, reference}, output, scratch.data(), stream, nullptr);
        }

        template <typename View>
            requires detail::DiagnosticVector<View, Domain>
        void energy(View velocity, EnergyStatistics<T>* output) {
            Reduce::template apply<false>(Energy<View>{velocity}, output, scratch.data(), stream, nullptr);
        }

        template <int accuracy, typename View>
            requires (accuracy == 2 || accuracy == 4) && detail::DiagnosticVector<View, Domain>
        void vorticity(View velocity, VorticityStatistics<T>* output) {
            Reduce::template apply<false>(Vorticity<accuracy, View>{velocity}, output, scratch.data(), stream, nullptr);
        }

        template <int order, typename Faces>
            requires detail::DiagnosticFaces<Faces, Domain> || detail::PoissonFaces<Faces, Domain, Faces::FieldType::periodic>
        void courant(Faces faces, float dt, CourantStatistics<T>* output) {
            Reduce::template apply<false>(Courant<order, Faces>{faces, T(dt)}, output, scratch.data(), stream, nullptr);
        }

        template <int accuracy, typename Faces, typename Target>
            requires ((accuracy == 2 || accuracy == 4) && detail::DiagnosticFaces<Faces, Domain> && detail::DiagnosticTarget<Target, Domain>) || (accuracy == 2 && detail::PoissonFaces<Faces, Domain, Faces::FieldType::periodic> && detail::ProjectionTarget<Target, Domain, Faces::FieldType::periodic>)
        void divergence(Faces faces, DivergenceStatistics<T>* output, Target target) {
            Reduce::template apply<false>(Divergence<accuracy, Faces, Target>{faces, target}, output, scratch.data(), stream, nullptr);
        }

        template <typename Op, detail::PoissonFaces<Domain, Op::periodic> Faces, detail::PoissonCell<Domain, Op::periodic, false> Rhs, detail::PoissonCell<Domain, Op::periodic, false> Read, detail::ProjectionTarget<Domain, Op::periodic> Target>
            requires detail::ProjectionOperator<Op, Domain, Op::periodic>
        void projection(const Op& op, Faces faces, Rhs rhs, Read phi, ProjectionStatistics<T>* output, Target target) {
            Reduce::template apply<false>(ProjectionResidual<Op, Faces, Rhs, Read, Target>{op, {faces, target}, rhs, phi}, output, scratch.data(), stream, nullptr);
        }

        template <int order, PeriodicAxes axes, detail::ProjectionOperator<Domain, axes> Op, detail::ProjectionView<Domain, axes, VectorLayout::Cell> Cells, detail::PoissonFaces<Domain, axes> Faces, detail::ProjectionTarget<Domain, axes> Target>
            requires detail::ProjectionTransfer<order, axes> && std::same_as<Cells, typename Cells::FieldType::ReadView>
        void cell_consistency(const Projection<Domain, axes>& project, const Op&, Cells cells, Faces faces, const BoundaryValues<float>& values, CellConsistency<T>* output, Target target) {
            Reduce::template apply<false>(Consistency<Op::accuracy, order, Cells, Faces, Target>{{faces, target}, cells, project.boundary.fixed, project.boundary.velocity_values(values)}, output, scratch.data(), stream, nullptr);
        }

        template <typename Step>
            requires Step::projected && std::same_as<typename Step::Domain, Domain>
        void projection(const Step& step, typename Step::Read rhs, ProjectionStatistics<T>* output) {
            const auto faces = step.state.face[step.state.current].read_view();
            if (step.pressure.expansion) projection(*step.pressure.op, faces, rhs, step.pressure.phi.read_view(), output, *step.pressure.expansion);
            else projection(*step.pressure.op, faces, rhs, step.pressure.phi.read_view(), output, nullptr);
        }

        template <typename Step>
            requires Step::projected && std::same_as<typename Step::Domain, Domain> && (!Step::mac)
        void cell_consistency(const Step& step, CellConsistency<T>* output) {
            const int n      = step.state.current;
            const auto cells = step.state.cell[n].read_view();
            const auto faces = step.state.face[n].read_view();
            if (step.pressure.expansion) cell_consistency<Step::PressureType::order>(step.pressure.projection, *step.pressure.op, cells, faces, step.pressure.values, output, *step.pressure.expansion);
            else cell_consistency<Step::PressureType::order>(step.pressure.projection, *step.pressure.op, cells, faces, step.pressure.values, output, nullptr);
        }

        static constexpr T volume = T(Domain::spacing.x) * T(Domain::spacing.y) * T(Domain::spacing.z);
        using Reduce              = TransformReduce<count, threads, block_limit>;

        struct Moments {
            T sum{}, absolute{}, squares{}, peak{};

            __device__ void add(T value) {
                const T magnitude = cuda::std::abs(value);
                sum += value;
                absolute += magnitude;
                squares += value * value;
                peak = cuda::std::fmax(peak, magnitude);
            }

            __device__ void operator+=(const Moments& other) {
                sum += other.sum;
                absolute += other.absolute;
                squares += other.squares;
                peak = cuda::std::fmax(peak, other.peak);
            }

            __device__ Norms<T> norms(unsigned samples) const { return {sum / samples, absolute / samples, cuda::std::sqrt(squares / samples), volume * absolute, cuda::std::sqrt(volume * squares), peak}; }
        };

        template <typename Element, int size>
        struct Totals {
            Element values[size]{};

            __device__ void operator+=(const Totals& other) {
#pragma unroll
                for (int c = 0; c < size; ++c) values[c] += other.values[c];
            }
        };

        struct Range {
            T low  = cuda::std::numeric_limits<T>::infinity();
            T high = -cuda::std::numeric_limits<T>::infinity();
            T sum{}, absolute{}, squares{};

            __device__ void operator+=(const Range& other) {
                low  = cuda::std::fmin(low, other.low);
                high = cuda::std::fmax(high, other.high);
                sum += other.sum;
                absolute += other.absolute;
                squares += other.squares;
            }
        };

        template <typename View>
        struct Statistics {
            static constexpr int channels = detail::channel_count<View>;
            using Partial                 = Totals<Range, channels>;
            View field;

            __device__ void accumulate(Partial& total, unsigned i) const {
                const auto data = load(field, index(i));
#pragma unroll
                for (int c = 0; c < channels; ++c) {
                    auto& result = total.values[c];
                    const T v    = data[c];
                    result.low   = cuda::std::fmin(result.low, v);
                    result.high  = cuda::std::fmax(result.high, v);
                    result.sum += v;
                    result.absolute += cuda::std::abs(v);
                    result.squares += v * v;
                }
            }

            __device__ void finish(const Partial& total, detail::ChannelResults<View, FieldStatistics<T>>& output) const {
#pragma unroll
                for (int c = 0; c < channels; ++c) {
                    const auto& r = total.values[c];
                    const FieldStatistics<T> result{r.low, r.high, r.sum, r.sum / count, r.absolute / count, cuda::std::sqrt(r.squares / count), cuda::std::fmax(-r.low, r.high), volume * r.sum};
                    if constexpr (channels == 1) output = result;
                    else output[c] = result;
                }
            }
        };

        template <typename View, typename Reference>
        struct Error {
            static constexpr int channels = detail::channel_count<View>;
            using Partial                 = Totals<Moments, 2 * channels>;
            View field;
            Reference reference;

            __device__ void accumulate(Partial& total, unsigned i) const {
                const int3 p     = index(i);
                const auto value = load(field, p);
                const auto exact = [&] {
                    if constexpr (detail::DiagnosticView<Reference, Domain>) return load(reference, p);
                    else if constexpr (std::is_void_v<typename View::Lattice>) {
                        return cuda::std::array<T, 3>{T(reference(Domain::template index_to_world<View::FieldType::X::location>(p)).x), T(reference(Domain::template index_to_world<View::FieldType::Y::location>(p)).y), T(reference(Domain::template index_to_world<View::FieldType::Z::location>(p)).z)};
                    } else {
                        const auto v = reference(Domain::template index_to_world<View::Lattice::location>(p));
                        if constexpr (channels == 1) return cuda::std::array<T, 1>{T(v)};
                        else if constexpr (channels == 2) return cuda::std::array<T, 2>{T(v.x), T(v.y)};
                        else if constexpr (channels == 3) return cuda::std::array<T, 3>{T(v.x), T(v.y), T(v.z)};
                        else return cuda::std::array<T, 4>{T(v.x), T(v.y), T(v.z), T(v.w)};
                    }
                }();
#pragma unroll
                for (int c = 0; c < channels; ++c) {
                    total.values[c].add(T(value[c]) - T(exact[c]));
                    total.values[channels + c].add(T(exact[c]));
                }
            }

            __device__ void finish(const Partial& total, detail::ChannelResults<View, ErrorStatistics<T>>& output) const {
#pragma unroll
                for (int c = 0; c < channels; ++c) {
                    const ErrorStatistics<T> result{total.values[c].norms(count), total.values[channels + c].norms(count)};
                    if constexpr (channels == 1) output = result;
                    else output[c] = result;
                }
            }
        };

        template <typename View>
        struct Energy {
            using Partial = Totals<T, 3>;
            View velocity;

            __device__ void accumulate(Partial& total, unsigned i) const {
                const auto data = load(velocity, index(i));
#pragma unroll
                for (int c = 0; c < 3; ++c) {
                    const T v = data[c];
                    total.values[c] += v * v;
                }
            }

            __device__ void finish(const Partial& total, EnergyStatistics<T>& output) const {
                EnergyStatistics<T> result{};
#pragma unroll
                for (int c = 0; c < 3; ++c) {
                    result.component[c] = T(.5) * volume * total.values[c];
                    result.total += result.component[c];
                }
                output = result;
            }
        };

        template <int accuracy, typename View>
        struct Vorticity {
            struct Component {
                T squares{}, peak{};

                __device__ void operator+=(const Component& other) {
                    squares += other.squares;
                    peak = cuda::std::fmax(peak, other.peak);
                }
            };

            using Partial = Totals<Component, 3>;
            View velocity;

            __device__ void accumulate(Partial& total, unsigned i) const {
                const int3 p    = index(i);
                const auto curl = [&] {
                    if constexpr (std::is_void_v<typename View::Lattice>) {
                        const cuda::std::array<Boundary<float>, 3> periodic{};
                        const cuda::std::array<BoundaryValues<float>, 3> zero{};
                        return float3{Operators<accuracy>::template curl<Axis::X>(velocity, p, periodic, zero), Operators<accuracy>::template curl<Axis::Y>(velocity, p, periodic, zero), Operators<accuracy>::template curl<Axis::Z>(velocity, p, periodic, zero)};
                    } else return Operators<accuracy>::curl(velocity, p, Boundary<float3>{}, BoundaryValues<float3>{});
                }();
                const auto data = cuda::std::bit_cast<cuda::std::array<float, 3>>(curl);
#pragma unroll
                for (int c = 0; c < 3; ++c) {
                    const T v = data[c];
                    total.values[c].squares += v * v;
                    total.values[c].peak = cuda::std::fmax(total.values[c].peak, cuda::std::abs(v));
                }
            }

            __device__ void finish(const Partial& total, VorticityStatistics<T>& output) const {
                VorticityStatistics<T> result{};
#pragma unroll
                for (int c = 0; c < 3; ++c) {
                    result.rms[c]              = cuda::std::sqrt(total.values[c].squares / count);
                    result.maximum_absolute[c] = total.values[c].peak;
                    result.squared_integral += volume * total.values[c].squares;
                }
                result.enstrophy = T(.5) * result.squared_integral;
                output           = result;
            }
        };

        template <typename Smoke, typename Heat>
        struct SmokeReduction {
            struct Partial {
                T low  = cuda::std::numeric_limits<T>::infinity();
                T high = -cuda::std::numeric_limits<T>::infinity();
                T cold = cuda::std::numeric_limits<T>::infinity();
                T hot  = -cuda::std::numeric_limits<T>::infinity();
                T sum{}, heat{}, x{}, y{}, z{};

                __device__ void operator+=(const Partial& other) {
                    low  = cuda::std::fmin(low, other.low);
                    high = cuda::std::fmax(high, other.high);
                    cold = cuda::std::fmin(cold, other.cold);
                    hot  = cuda::std::fmax(hot, other.hot);
                    sum += other.sum;
                    heat += other.heat;
                    x += other.x;
                    y += other.y;
                    z += other.z;
                }
            };

            Smoke smoke;
            Heat temperature;

            __device__ void accumulate(Partial& total, unsigned i) const {
                const auto p = index(i);
                const T q    = smoke.load(p);
                const T t    = temperature.load(p);
                total.low    = cuda::std::fmin(total.low, q);
                total.high   = cuda::std::fmax(total.high, q);
                total.cold   = cuda::std::fmin(total.cold, t);
                total.hot    = cuda::std::fmax(total.hot, t);
                total.sum += q;
                total.heat += t;
                total.x += q * p.x;
                total.y += q * p.y;
                total.z += q * p.z;
            }

            __device__ void finish(const Partial& total, SmokeStatistics<T>& output) const {
                constexpr auto o  = Domain::origin;
                constexpr auto h  = Domain::spacing;
                const auto center = [&](T moment, T origin, T spacing) {
                    if (total.sum == T(0)) return cuda::std::numeric_limits<T>::quiet_NaN();
                    return origin + (moment / total.sum + T(.5)) * spacing;
                };
                output = {total.low, total.high, volume * total.sum, {center(total.x, o.x, h.x), center(total.y, o.y, h.y), center(total.z, o.z, h.z)}, total.cold, total.hot, volume * total.heat};
            }
        };

        template <int order, typename Faces>
        struct Courant {
            struct Partial {
                T x{}, y{}, z{}, outflow{}, speed_squared{};

                __device__ void operator+=(const Partial& other) {
                    x             = cuda::std::fmax(x, other.x);
                    y             = cuda::std::fmax(y, other.y);
                    z             = cuda::std::fmax(z, other.z);
                    outflow       = cuda::std::fmax(outflow, other.outflow);
                    speed_squared = cuda::std::fmax(speed_squared, other.speed_squared);
                }
            };

            Faces faces;
            T dt;

            __device__ void accumulate(Partial& total, unsigned i) const {
                constexpr auto n   = Domain::resolution;
                const int3 p       = index(i);
                const T x          = faces.x.load(p);
                const T y          = faces.y.load(p);
                const T z          = faces.z.load(p);
                constexpr int axes = static_cast<int>(Faces::FieldType::periodic);
                const T right      = faces.x.load((axes & 1) && p.x + 1 == n.x ? 0 : p.x + 1, p.y, p.z);
                const T top        = faces.y.load(p.x, (axes & 2) && p.y + 1 == n.y ? 0 : p.y + 1, p.z);
                const T back       = faces.z.load(p.x, p.y, (axes & 4) && p.z + 1 == n.z ? 0 : p.z + 1);
                using Cell         = Field<Domain, FP32, Location::Cell, Storage::Linear, Faces::FieldType::periodic, NoGhost>;
                const auto flux    = [&]<Axis axis>() {
                    const T lo = Interface<Cell, axis>::template speed<order>(faces, p, 0u);
                    const T hi = Interface<Cell, axis>::template speed<order>(faces, Interface<Cell, axis>::right(p), 0u);
                    return (cuda::std::fmax(-lo, T(0)) + cuda::std::fmax(hi, T(0))) / T(FieldAxis<Cell, axis>::spacing);
                };
                const T rate = flux.template operator()<Axis::X>() + flux.template operator()<Axis::Y>() + flux.template operator()<Axis::Z>();
                const T u = x + right, v = y + top, w = z + back;
                total += Partial{cuda::std::fmax(cuda::std::abs(x), cuda::std::abs(right)), cuda::std::fmax(cuda::std::abs(y), cuda::std::abs(top)), cuda::std::fmax(cuda::std::abs(z), cuda::std::abs(back)), rate, T(.25) * (u * u + v * v + w * w)};
            }

            __device__ void finish(const Partial& total, CourantStatistics<T>& output) const {
                constexpr auto h = Domain::spacing;
                const T x        = dt * total.x / h.x;
                const T y        = dt * total.y / h.y;
                const T z        = dt * total.z / h.z;
                output           = {{x, y, z}, cuda::std::fmax(x, cuda::std::fmax(y, z)), x + y + z, dt * total.outflow, cuda::std::sqrt(total.speed_squared)};
            }
        };

        template <int accuracy, typename Faces, typename Target>
        struct Divergence {
            using Partial = Totals<Moments, 2>;
            Faces faces;
            Target target;

            __device__ T value(int3 p) const {
                const cuda::std::array<Boundary<float>, 3> periodic{};
                const cuda::std::array<BoundaryValues<float>, 3> zero{};
                return Operators<accuracy>::divergence(faces, p, periodic, zero);
            }

            __device__ T prescribed(int3 p) const {
                if constexpr (std::is_null_pointer_v<Target>) return T(0);
                else return target.load(p);
            }

            __device__ void accumulate(Partial& total, unsigned i) const {
                const int3 p = index(i);
                const T d    = value(p);
                total.values[0].add(d);
                total.values[1].add(prescribed(p) - d);
            }

            __device__ void finish(const Partial& total, DivergenceStatistics<T>& output) const { output = {total.values[0].norms(count), total.values[1].norms(count)}; }
        };

        template <typename Op, typename Faces, typename Rhs, typename Read, typename Target>
        struct ProjectionResidual {
            using Partial = Totals<Moments, 4>;
            Op op;
            Divergence<Op::accuracy, Faces, Target> velocity;
            Rhs rhs;
            Read phi;

            __device__ void accumulate(Partial& total, unsigned i) const {
                const int3 p       = index(i);
                const T b          = rhs.load(p);
                const T residual   = b - T(op.apply(phi, p));
                const T constraint = velocity.prescribed(p) - velocity.value(p);
                total.values[0].add(b);
                total.values[1].add(residual);
                total.values[2].add(constraint);
                total.values[3].add(residual - constraint);
            }

            __device__ void finish(const Partial& total, ProjectionStatistics<T>& output) const { output = {total.values[0].norms(count), total.values[1].norms(count), total.values[2].norms(count), total.values[3].norms(count)}; }
        };

        template <int accuracy, int transfer_order, typename Cells, typename Faces, typename Target>
        struct Consistency {
            using Partial = Totals<Moments, 5>;
            Divergence<accuracy, Faces, Target> velocity;
            Cells cells;
            unsigned fixed;
            BoundaryValues<float> values;

            __device__ void accumulate(Partial& total, unsigned i) const {
                const int3 p = index(i);
                const T s    = velocity.prescribed(p);
                total.values[0].add(s - velocity.value(p));
                const auto direction = [&]<Axis axis>(auto face) {
                    using Geometry         = FieldAxis<typename Cells::Lattice, axis>;
                    auto& difference       = total.values[2 + static_cast<int>(axis)];
                    const auto interpolate = [&](int delta) {
                        int3 q = p;
                        Geometry::component(q) += delta;
                        return ProjectionBoundary<Cells::FieldType::periodic>::template predict<axis, transfer_order>(cells, q, fixed, values);
                    };
                    const float center = interpolate(0);
                    difference.add(T(center) - T(face.load(p)));
                    if constexpr (!Geometry::periodic) {
                        const float next = interpolate(1);
                        if (Geometry::component(p) == Geometry::length - 1) {
                            int3 end = p;
                            ++Geometry::component(end);
                            difference.add(T(next) - T(face.load(end)));
                        }
                        return (next - center) * (1.f / Geometry::spacing);
                    }
                    return Difference<accuracy>::template first<Placement::Staggered, true>([&](int delta) { return delta == 0 ? center : interpolate(delta); }, 1.f / Geometry::spacing);
                };
                const float x = direction.template operator()<Axis::X>(velocity.faces.x);
                const float y = direction.template operator()<Axis::Y>(velocity.faces.y);
                const float z = direction.template operator()<Axis::Z>(velocity.faces.z);
                total.values[1].add(s - T(x + y + z));
            }

            __device__ void finish(const Partial& total, CellConsistency<T>& output) const { output = {total.values[0].norms(count), total.values[1].norms(count), {total.values[2].norms(Faces::FieldType::X::active_box.size()), total.values[3].norms(Faces::FieldType::Y::active_box.size()), total.values[4].norms(Faces::FieldType::Z::active_box.size())}}; }
        };

    private:
        static constexpr std::size_t scratch_bytes = Reduce::template byte_count<Totals<Moments, 8>>;
        cuda::stream_ref stream;
        cuda::buffer<std::byte, cuda::mr::device_accessible> scratch;

        __device__ static int3 index(unsigned i) {
            constexpr auto n   = Domain::resolution;
            const unsigned row = i / n.x;
            return {static_cast<int>(i % n.x), static_cast<int>(row % n.y), static_cast<int>(row / n.y)};
        }

        template <typename View>
        __device__ static auto load(View field, int3 p) {
            if constexpr (std::is_void_v<typename View::Lattice>) return cuda::std::array<float, detail::channel_count<View>>{field.x.load(p), field.y.load(p), field.z.load(p)};
            else return cuda::std::bit_cast<cuda::std::array<float, detail::channel_count<View>>>(field.load(p));
        }
    };
}
#endif
