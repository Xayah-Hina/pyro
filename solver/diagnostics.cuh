#ifndef PYRO_SOLVER_DIAGNOSTICS_CUH
#define PYRO_SOLVER_DIAGNOSTICS_CUH
#include "solver/core/reduction.cuh"
#include "solver/fluid/integration.cuh"
#include "solver/fluid/projection.cuh"
#include "solver/grid/control_volume.cuh"
#include "solver/grid/field.cuh"
#include "solver/numerics/differential_operators.cuh"
#include <algorithm>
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
#include <utility>

namespace pyro {
    struct MassBalance {
        double initial{}, final{}, source{}, decay{}, diffusion{};
        FluxBudget transport{};

        void accumulate(const FluxBudget* stages, Integration method, double dt) {
            for (int i = 0; i < Stage::count(method); ++i) {
                const auto& r      = stages[i];
                const double scale = dt * Stage::at(method, i).weight;
                transport += FluxBudget{0., scale * r.low_x, scale * r.high_x, scale * r.low_y, scale * r.high_y, scale * r.low_z, scale * r.high_z};
            }
        }

        void accumulate_diffusion(const FluxBudget* stages, Splitting splitting, double dt) {
            if (splitting == Splitting::Lie) diffusion -= dt * stages[0].outflow();
            else diffusion -= .5 * dt * (stages[0].outflow() + stages[1].outflow());
        }

        double error() const { return final - initial + transport.outflow() - source - decay - diffusion; }
    };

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
        concept DiagnosticView = FieldView<View, false> && OnGrid<View, Domain>;

        template <typename View, typename Domain>
        concept DiagnosticScalar = DiagnosticView<View, Domain> && std::same_as<typename View::FieldType::Value, float> && (View::Lattice::location == Location::Cell);

        template <typename View, typename Domain>
        concept DiagnosticVector = DiagnosticView<View, Domain> && std::same_as<typename View::FieldType::Value, float3>;

        template <typename View, typename Domain>
        concept DiagnosticFaces = DiagnosticVector<View, Domain> && (View::FieldType::vector_layout == VectorLayout::MAC);

        template <typename View, typename Domain>
        concept DiagnosticTarget = std::is_null_pointer_v<View> || DiagnosticScalar<View, Domain>;

        template <typename View, typename Reference, typename Domain>
        concept ReferenceField = DiagnosticView<Reference, Domain> && std::same_as<typename Reference::FieldType::Value, typename View::FieldType::Value> && same_site<typename View::FieldType, typename Reference::FieldType>;

        template <typename View, typename Result>
        using ChannelResults = std::conditional_t<field_channels<typename View::FieldType> == 1, Result, cuda::std::array<Result, field_channels<typename View::FieldType>>>;
    }

    template <typename Domain, typename T, int threads, unsigned block_limit>
        requires (std::same_as<T, float> || std::same_as<T, double>)
    struct Diagnostics {
        static constexpr unsigned count = Domain::template index_box<Location::Cell>().size();

        Diagnostics(cuda::stream_ref stream, cuda::device_memory_pool& pool)
            : stream(stream),
              scratch(stream, pool.as_ref()) {
            if constexpr (scratch_bytes > 0) scratch = cuda::make_buffer<std::byte>(stream, pool.as_ref(), scratch_bytes, cuda::no_init);
        }

        template <detail::DiagnosticScalar<Domain> Smoke, detail::DiagnosticScalar<Domain> Heat>
        void smoke(Smoke field, Heat temperature, SmokeStatistics<T>* output) {
            Reduce::template apply<false>(SmokeReduction<Smoke, Heat>{field, temperature}, output, scratch.data(), stream, nullptr);
        }

        template <typename View>
            requires detail::DiagnosticView<View, Domain>
        void statistics(View field, detail::ChannelResults<View, FieldStatistics<T>>* output) {
            FieldReduce<View>::template apply<false>(Statistics<View>{field}, output, scratch.data(), stream, nullptr);
        }

        template <typename View, typename Reference>
            requires detail::DiagnosticView<View, Domain> && (!requires { typename Reference::FieldType; } || detail::ReferenceField<View, Reference, Domain>)
        void error(View field, Reference reference, detail::ChannelResults<View, ErrorStatistics<T>>* output) {
            FieldReduce<View>::template apply<false>(Error<View, Reference>{field, reference}, output, scratch.data(), stream, nullptr);
        }

        template <typename View>
            requires detail::DiagnosticVector<View, Domain>
        void energy(View velocity, EnergyStatistics<T>* output) {
            FieldReduce<View>::template apply<false>(Energy<View>{velocity}, output, scratch.data(), stream, nullptr);
        }

        template <int accuracy, typename View, typename Rules, typename Values>
            requires (accuracy == 2 || accuracy == 4) && detail::DiagnosticVector<View, Domain>
        void vorticity(View velocity, const Rules& rules, const Values& values, VorticityStatistics<T>* output) {
            using Curl = typename Vorticity<accuracy, View, Rules, Values>::Curl;
            FieldReduce<Curl>::template apply<false>(Vorticity<accuracy, View, Rules, Values>{velocity, rules, values}, output, scratch.data(), stream, nullptr);
        }

        template <typename Faces>
            requires detail::DiagnosticFaces<Faces, Domain>
        void courant(Faces faces, float dt, CourantStatistics<T>* output) {
            Reduce::template apply<false>(Courant<Faces>{faces, T(dt)}, output, scratch.data(), stream, nullptr);
        }

        template <typename Faces, typename Target>
            requires detail::DiagnosticFaces<Faces, Domain> && detail::DiagnosticTarget<Target, Domain>
        void divergence(Faces faces, DivergenceStatistics<T>* output, Target target) {
            Reduce::template apply<false>(Divergence<Faces, Target>{faces, target}, output, scratch.data(), stream, nullptr);
        }

        template <typename Op, detail::PoissonFaces<Domain> Faces, detail::PoissonCell<Domain, false> Rhs, detail::PoissonCell<Domain, false> Read, detail::ProjectionTarget<Domain> Target>
            requires detail::ProjectionOperator<Op, Domain>
        void projection(const Op& op, Faces faces, Rhs rhs, Read phi, ProjectionStatistics<T>* output, Target target) {
            Reduce::template apply<false>(ProjectionResidual<Op, Faces, Rhs, Read, Target>{op, {faces, target}, rhs, phi}, output, scratch.data(), stream, nullptr);
        }

        template <detail::ProjectionView<Domain, VectorLayout::Cell> Cells, detail::PoissonFaces<Domain> Faces, detail::ProjectionTarget<Domain> Target>
            requires std::same_as<Cells, typename Cells::FieldType::ReadView>
        void cell_consistency(const Projection<Domain>& project, Cells cells, Faces faces, const BoundaryValues<float>& values, CellConsistency<T>* output, Target target) {
            Reduce::template apply<false>(Consistency<Cells, Faces, Target>{{faces, target}, cells, project.boundary.fixed, project.boundary.velocity_values(values)}, output, scratch.data(), stream, nullptr);
        }

        template <typename Step>
            requires std::same_as<typename Step::Domain, Domain>
        void projection(const Step& step, typename Step::Read rhs, ProjectionStatistics<T>* output) {
            const auto faces = step.state.face[step.state.current].read_view();
            if (step.pressure.expansion) projection(*step.pressure.op, faces, rhs, step.pressure.phi.read_view(), output, *step.pressure.expansion);
            else projection(*step.pressure.op, faces, rhs, step.pressure.phi.read_view(), output, nullptr);
        }

        template <typename Step>
            requires std::same_as<typename Step::Domain, Domain> && (!Step::mac)
        void cell_consistency(const Step& step, CellConsistency<T>* output) {
            const int n      = step.state.current;
            const auto cells = step.state.cell[n].read_view();
            const auto faces = step.state.face[n].read_view();
            if (step.pressure.expansion) cell_consistency(step.pressure.projection, cells, faces, step.pressure.values, output, *step.pressure.expansion);
            else cell_consistency(step.pressure.projection, cells, faces, step.pressure.values, output, nullptr);
        }

        static constexpr T volume = T(Domain::spacing.x) * T(Domain::spacing.y) * T(Domain::spacing.z);
        using Reduce              = TransformReduce<count, threads, block_limit>;

        template <typename View>
        __host__ __device__ static constexpr unsigned samples(int c) {
            if constexpr (!std::is_void_v<typename View::Lattice>) return View::Lattice::active_box.size();
            else return c == 0 ? View::FieldType::X::active_box.size() : c == 1 ? View::FieldType::Y::active_box.size() : View::FieldType::Z::active_box.size();
        }

        template <typename View>
        using FieldReduce = TransformReduce<std::max({samples<View>(0), samples<View>(1), samples<View>(2)}), threads, block_limit>;

        template <typename View, typename Action>
        __device__ static void visit(unsigned i, const Action& action) {
            if constexpr (std::is_void_v<typename View::Lattice>) {
                const auto plane = [&]<int c, typename Lattice>() {
                    if (i >= Lattice::active_box.size()) return;
                    const auto p = ControlVolume<Lattice>::index(i);
                    action.template operator()<c, Lattice>(p, T(ControlVolume<Lattice>::weight(p)));
                };
                plane.template operator()<0, typename View::FieldType::X>();
                plane.template operator()<1, typename View::FieldType::Y>();
                plane.template operator()<2, typename View::FieldType::Z>();
            } else {
                using Lattice  = typename View::Lattice;
                const auto p   = ControlVolume<Lattice>::index(i);
                const T weight = ControlVolume<Lattice>::weight(p);
                [&]<std::size_t... c>(std::index_sequence<c...>) { (action.template operator()<int(c), Lattice>(p, weight), ...); }(std::make_index_sequence<field_channels<typename View::FieldType>>{});
            }
        }

        template <int c, typename View>
        __device__ static T read(View field, int3 p) {
            if constexpr (std::is_void_v<typename View::Lattice>) return FieldAxis<typename View::FieldType::X, Axis(c)>::component(field).load(p);
            else return cuda::std::bit_cast<cuda::std::array<float, field_channels<typename View::FieldType>>>(field.load(p))[c];
        }

        struct Moments {
            T sum{}, absolute{}, squares{}, peak{}, integral_absolute{}, integral_squares{};

            __device__ void add(T value) { add(value, T(1)); }
            __device__ void add(T value, T weight) {
                const T magnitude = cuda::std::abs(value);
                sum += value;
                absolute += magnitude;
                squares += value * value;
                integral_absolute += weight * magnitude;
                integral_squares += weight * value * value;
                peak = cuda::std::fmax(peak, magnitude);
            }

            __device__ void operator+=(const Moments& other) {
                sum += other.sum;
                absolute += other.absolute;
                squares += other.squares;
                integral_absolute += other.integral_absolute;
                integral_squares += other.integral_squares;
                peak = cuda::std::fmax(peak, other.peak);
            }

            __device__ Norms<T> norms(unsigned samples) const { return {sum / samples, absolute / samples, cuda::std::sqrt(squares / samples), volume * integral_absolute, cuda::std::sqrt(volume * integral_squares), peak}; }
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
            T sum{}, absolute{}, squares{}, integral{};

            __device__ void operator+=(const Range& other) {
                low  = cuda::std::fmin(low, other.low);
                high = cuda::std::fmax(high, other.high);
                sum += other.sum;
                absolute += other.absolute;
                squares += other.squares;
                integral += other.integral;
            }
        };

        template <typename View>
        struct Statistics {
            static constexpr int channels = field_channels<typename View::FieldType>;
            using Partial                 = Totals<Range, channels>;
            View field;

            __device__ void accumulate(Partial& total, unsigned i) const {
                visit<View>(i, [&]<int c, typename Lattice>(int3 p, T weight) {
                    auto& result = total.values[c];
                    const T v    = read<c>(field, p);
                    result.low   = cuda::std::fmin(result.low, v);
                    result.high  = cuda::std::fmax(result.high, v);
                    result.sum += v;
                    result.absolute += cuda::std::abs(v);
                    result.squares += v * v;
                    result.integral += weight * v;
                });
            }

            __device__ void finish(const Partial& total, detail::ChannelResults<View, FieldStatistics<T>>& output) const {
#pragma unroll
                for (int c = 0; c < channels; ++c) {
                    const auto& r = total.values[c];
                    const auto n  = samples<View>(c);
                    const FieldStatistics<T> result{r.low, r.high, r.sum, r.sum / n, r.absolute / n, cuda::std::sqrt(r.squares / n), cuda::std::fmax(-r.low, r.high), volume * r.integral};
                    if constexpr (channels == 1) output = result;
                    else output[c] = result;
                }
            }
        };

        template <typename View, typename Reference>
        struct Error {
            static constexpr int channels = field_channels<typename View::FieldType>;
            using Partial                 = Totals<Moments, 2 * channels>;
            View field;
            Reference reference;

            __device__ void accumulate(Partial& total, unsigned i) const {
                visit<View>(i, [&]<int c, typename Lattice>(int3 p, T weight) {
                    const T exact = [&]() -> T {
                        if constexpr (detail::DiagnosticView<Reference, Domain>) return read<c>(reference, p);
                        else {
                            const auto value = reference(Domain::template index_to_world<Lattice::location>(p));
                            if constexpr (channels == 1) return value;
                            else if constexpr (c == 0) return value.x;
                            else if constexpr (c == 1) return value.y;
                            else if constexpr (c == 2) return value.z;
                            else return value.w;
                        }
                    }();
                    total.values[c].add(read<c>(field, p) - exact, weight);
                    total.values[channels + c].add(exact, weight);
                });
            }

            __device__ void finish(const Partial& total, detail::ChannelResults<View, ErrorStatistics<T>>& output) const {
#pragma unroll
                for (int c = 0; c < channels; ++c) {
                    const auto n = samples<View>(c);
                    const ErrorStatistics<T> result{total.values[c].norms(n), total.values[channels + c].norms(n)};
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
                visit<View>(i, [&]<int c, typename Lattice>(int3 p, T weight) {
                    const T v = read<c>(velocity, p);
                    total.values[c] += weight * v * v;
                });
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

        template <int accuracy, typename View, typename Rules, typename Values>
        struct Vorticity {
            using Curl = typename VectorField<Domain, FP32, detail::curl_layout<View>, Storage::Linear, NoGhost>::ReadView;
            struct Component {
                T squares{}, peak{}, integral{};

                __device__ void operator+=(const Component& other) {
                    squares += other.squares;
                    integral += other.integral;
                    peak = cuda::std::fmax(peak, other.peak);
                }
            };

            using Partial = Totals<Component, 3>;
            View velocity;
            Rules rules;
            Values values;

            __device__ void accumulate(Partial& total, unsigned i) const {
                visit<Curl>(i, [&]<int c, typename Lattice>(int3 p, T weight) {
                    const T v = [&] {
                        if constexpr (std::is_void_v<typename View::Lattice>) return DifferentialOperators<accuracy>::template curl<Axis(c)>(velocity, p, rules, values);
                        else {
                            const auto curl = DifferentialOperators<accuracy>::curl(velocity, p, rules, values);
                            return FieldAxis<Lattice, Axis(c)>::component(curl);
                        }
                    }();
                    auto& component = total.values[c];
                    component.squares += v * v;
                    component.integral += weight * v * v;
                    component.peak = cuda::std::fmax(component.peak, cuda::std::abs(v));
                });
            }

            __device__ void finish(const Partial& total, VorticityStatistics<T>& output) const {
                VorticityStatistics<T> result{};
#pragma unroll
                for (int c = 0; c < 3; ++c) {
                    result.rms[c]              = cuda::std::sqrt(total.values[c].squares / samples<Curl>(c));
                    result.maximum_absolute[c] = total.values[c].peak;
                    result.squared_integral += volume * total.values[c].integral;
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

        template <typename Faces>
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
                const int3 p     = index(i);
                const T x        = faces.x.load(p);
                const T y        = faces.y.load(p);
                const T z        = faces.z.load(p);
                const T right    = faces.x.load(p.x + 1, p.y, p.z);
                const T top      = faces.y.load(p.x, p.y + 1, p.z);
                const T back     = faces.z.load(p.x, p.y, p.z + 1);
                constexpr auto h = Domain::spacing;
                const auto flux  = [](T a, T b) { return cuda::std::fmax(-a, T(0)) + cuda::std::fmax(b, T(0)); };
                const T rate     = flux(x, right) / h.x + flux(y, top) / h.y + flux(z, back) / h.z;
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

        template <typename Faces, typename Target>
        struct Divergence {
            using Partial = Totals<Moments, 2>;
            Faces faces;
            Target target;

            __device__ T value(int3 p) const { return DifferentialOperators<2>::divergence(faces, p); }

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
            Divergence<Faces, Target> velocity;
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

        template <typename Cells, typename Faces, typename Target>
        struct Consistency {
            using Partial = Totals<Moments, 5>;
            Divergence<Faces, Target> velocity;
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
                        return ProjectionBoundary::predict<axis>(cells, q, fixed, values);
                    };
                    const float center = interpolate(0);
                    difference.add(T(center) - T(face.load(p)), Geometry::component(p) == 0 ? T(.5) : T(1));
                    const float next = interpolate(1);
                    if (Geometry::component(p) == Geometry::length - 1) {
                        int3 end = p;
                        ++Geometry::component(end);
                        difference.add(T(next) - T(face.load(end)), T(.5));
                    }
                    return (next - center) * (1.f / Geometry::spacing);
                };
                const float x = direction.template operator()<Axis::X>(velocity.faces.x);
                const float y = direction.template operator()<Axis::Y>(velocity.faces.y);
                const float z = direction.template operator()<Axis::Z>(velocity.faces.z);
                total.values[1].add(s - T(x + y + z));
            }

            __device__ void finish(const Partial& total, CellConsistency<T>& output) const { output = {total.values[0].norms(count), total.values[1].norms(count), {total.values[2].norms(Faces::FieldType::X::active_box.size()), total.values[3].norms(Faces::FieldType::Y::active_box.size()), total.values[4].norms(Faces::FieldType::Z::active_box.size())}}; }
        };

    private:
        static constexpr std::size_t scratch_bytes = TransformReduce<Domain::template index_box<Location::Vertex>().size(), threads, block_limit>::template byte_count<Totals<Moments, 8>>;
        cuda::stream_ref stream;
        cuda::buffer<std::byte, cuda::mr::device_accessible> scratch;

        __device__ static int3 index(unsigned i) {
            constexpr auto n   = Domain::resolution;
            const unsigned row = i / n.x;
            return {static_cast<int>(i % n.x), static_cast<int>(row % n.y), static_cast<int>(row / n.y)};
        }
    };
}
#endif
