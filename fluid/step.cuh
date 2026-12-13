#ifndef PYRO_FLUID_STEP_CUH
#define PYRO_FLUID_STEP_CUH
#include "advection.cuh"
#include "projection.cuh"
#include "state.cuh"
#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cuda/buffer>
#include <cuda/std/array>
#include <functional>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace pyro {
    enum struct CarrierTime : unsigned char { Old, New, Interpolated };
    enum struct StepControl : unsigned char { Fixed, Tolerance };

    template <typename Report>
    struct StepReports {
        Report latest;
        Report first_failure;
        std::uint64_t failed_step;

        __host__ __device__ bool record(std::uint64_t step) {
            if (latest.status != SolveStatus::Breakdown && latest.status != SolveStatus::IncompatibleRhs) return false;
            if (first_failure.status == SolveStatus::Running) {
                first_failure = latest;
                failed_step = step;
            }
            return true;
        }

        void raise() const {
            if (first_failure.status == SolveStatus::Running) return;
            const auto reason = first_failure.status == SolveStatus::Breakdown ? "Breakdown" : "IncompatibleRhs";
            throw std::runtime_error("Pressure solve failed at step " + std::to_string(failed_step) + ": " + reason
                                     + ", residual RMS " + std::to_string(first_failure.true_rms) + ", RHS mean " + std::to_string(first_failure.rhs_mean));
        }
    };

    namespace detail {
        template <typename Report>
        struct StepStatus {
            StepReports<Report>* reports;
            std::uint64_t step;

            __device__ bool failed() const {
                const auto status = reports->latest.status;
                if (status != SolveStatus::Breakdown && status != SolveStatus::IncompatibleRhs) return false;
                if (!(blockIdx.x | blockIdx.y | blockIdx.z | threadIdx.x | threadIdx.y | threadIdx.z)) reports->record(step);
                return true;
            }
        };
    }

    template <typename State, typename Matrix = PoissonOperator<typename State::Domain, State::periodic, PoissonStencil::Second>,
              int transfer_order = 2, StepControl control = StepControl::Fixed,
              typename ExpansionField = Field<typename State::Domain, FP32, Location::Cell, Storage::Linear, State::periodic>>
        requires detail::ProjectionOperator<Matrix, typename State::Domain, State::periodic>
              && detail::ProjectionTransfer<transfer_order, State::periodic>
              && detail::PoissonCell<typename ExpansionField::ReadView, typename State::Domain, State::periodic>
    struct Step {
        using Domain = typename State::Domain;
        using Velocity = typename State::Velocity;
        using Faces = typename State::FaceVelocity;
        using Expansion = typename ExpansionField::ReadView;
        using Operator = std::remove_cv_t<Matrix>;
        static constexpr auto axes = State::periodic;
        static constexpr bool periodic = axes == PeriodicAxes::XYZ;
        static constexpr bool mac = Velocity::vector_layout == VectorLayout::MAC;
        static constexpr bool fixed = control == StepControl::Fixed;
        static constexpr int reconstruction_order = transfer_order;
        using Project = Projection<Domain, axes>;
        using Potential = Field<Domain, FP32, Location::Cell, Storage::Linear, axes>;
        using Read = typename Potential::ReadView;
        using Write = typename Potential::WriteView;
        using Buffer = cuda::buffer<std::byte, cuda::mr::device_accessible>;
        using Pinned = decltype(cuda::make_pinned_buffer<std::byte>(std::declval<cuda::stream_ref>(), std::size_t{}, cuda::no_init));

        template <Location site>
        struct MapGroup {
            using Coordinate = Field<Domain, std::conditional_t<periodic, FP32, FP32x4>, site, Storage::Linear, axes>;
            static constexpr auto count = Coordinate::active_box.size();
            static constexpr auto byte_count = (count * (periodic ? 3 : 4) * sizeof(float) + alignof(float4) - 1) / alignof(float4) * alignof(float4);
            std::size_t index;

            template <bool writable>
            static auto view(std::byte* storage) {
                using View = typename Coordinate::template View<writable>;
                if constexpr (periodic) {
                    auto* data = reinterpret_cast<float*>(storage);
                    return cuda::std::array<View, 3>{View{{data}}, View{{data + count}}, View{{data + 2 * count}}};
                } else return View{{reinterpret_cast<float4*>(storage)}};
            }
        };

        State& state;
        cuda::stream_ref stream;
        const Project projection;
        const AdvectionBoundary<axes> passive_boundary;
        const AdvectionBoundary<axes, true> velocity_boundary;
        std::optional<Operator> op;
        Potential phi;
        Buffer workspace;
        std::optional<PeriodicPoisson<Domain>> fft;
        BoundaryValues<float> projection_values{};
        std::optional<Expansion> expansion;
        std::uint64_t submitted{};
        std::size_t velocity_bytes{}, projection_bytes{}, passive_bytes{};

        Step(State& state, const FlowConditions& conditions, cuda::stream_ref stream, cuda::device_memory_pool& pool)
            : state(state), stream(stream), projection(conditions), passive_boundary(conditions), velocity_boundary(conditions),
              phi(stream, pool), workspace(stream, pool.as_ref()),
              pool(pool), reports(stream, pool.as_ref()) {}

        Step(State& state, cuda::stream_ref stream, cuda::device_memory_pool& pool) requires periodic
            : Step(state, {}, stream, pool) {}

        Step(const Step&) = delete;
        Step& operator=(const Step&) = delete;

        template <typename Op, typename Trace, Filter filter, bool reuse_target = false, typename... Values>
            requires (sizeof...(Values) == (periodic ? 0 : 1))
        void bind_velocity(Values&... values) {
            velocity_bytes = Op::template Workspace<Velocity, Velocity, reuse_target>::byte_count;
            predict = [this, &values...](float dt) {
                const int n = state.current;
                auto& fields = [&]() -> auto& {
                    if constexpr (mac) return state.face;
                    else return state.cell;
                }();
                transport<Op, Trace, filter, CarrierTime::Old, reuse_target, true>(fields[n].read_view(), fields[1 - n].write_view(), dt, values...);
            };
        }

        template <typename Op, typename Trace, Filter filter, bool reuse_target = false, typename... Values>
            requires (!mac && sizeof...(Values) == (periodic ? 0 : 1))
        void bind_face_prediction(Values&... values) {
            face_bytes = Op::template Workspace<Faces, Faces, reuse_target>::byte_count;
            predict_faces = [this, &values...](float dt) {
                const int n = state.current;
                transport<Op, Trace, filter, CarrierTime::Old, reuse_target, true>(state.face[n].read_view(), state.face[1 - n].write_view(), dt, values...);
            };
        }

        void bind_fft(const Operator& matrix = Operator{}) requires (periodic && fixed && Operator::constant_coefficient) {
            op.emplace(matrix);
            fft.emplace(stream, pool);
            projection_bytes = fft->fft.byte_count;
            setup = [this] {
                fft->fft.bind(workspace.data());
                const auto solver = Project::bind_fft(*op, *fft);
                solve = [this, solver](int slot, Read rhs, InitialGuess, std::uint64_t, bool) {
                    solver.launch(solver.op, rhs, phi, stream);
                    correct(slot, nullptr);
                };
            };
        }

        template <KrylovMethod method, InitialGuess guess = InitialGuess::Zero, typename Solver = Krylov<Domain, axes>,
                  MultigridProjection mode = MultigridProjection::Fused, typename System, typename Budget, typename Inverse = std::nullptr_t>
            requires (fixed == std::same_as<Budget, FixedBudget>)
        auto bind_krylov(System& system, Budget budget, Inverse inverse = nullptr) {
            using Work = typename Solver::template Work<method, std::remove_cv_t<System>>;
            using Report = typename Solver::Report;
            if constexpr (method == KrylovMethod::MGPCG) op.emplace(system.op);
            else op.emplace(system);
            return bind_iteration<guess, Work, Report>([this, &system, budget, inverse]<InitialGuess start>(Work work, Report* output) {
                if constexpr (method == KrylovMethod::MGPCG) return Project::template bind_krylov<method, start, Solver, mode>(system, work, budget, stream, output, inverse);
                else return Project::template bind_krylov<method, start, Solver, mode>(*op, work, budget, stream, output, inverse);
            });
        }

        template <InitialGuess guess = InitialGuess::Zero, typename MG, typename Budget>
            requires (fixed == std::same_as<Budget, typename MG::FixedBudget>)
        auto bind_multigrid(MG& mg, Budget budget) {
            op.emplace(mg.op);
            return bind_iteration<guess, typename MG::Workspace, typename MG::Report>(
                [this, &mg, budget]<InitialGuess start>(typename MG::Workspace work, typename MG::Report* output) {
                    return Project::template bind_multigrid<start>(mg, work, budget, stream, output);
                });
        }

        template <typename Op, typename Trace, Filter filter, CarrierTime time = CarrierTime::New, bool reuse_target = false,
                  typename Slots, typename... Args>
        void add_field(Slots& fields, Args&&... args) {
            bind_views(fields, [this](auto views, auto values) {
                using FieldType = typename decltype(views[0].first)::FieldType;
                passive_bytes = std::max(passive_bytes, Op::template Workspace<FieldType, FieldType, reuse_target>::byte_count);
                fused.emplace_back([this, views, values](float dt) {
                    const int n = state.current;
                    if constexpr (periodic) transport<Op, Trace, filter, time, reuse_target, false>(views[n].first, views[1 - n].second, dt);
                    else {
                        prepare_texture(views[n]);
                        transport<Op, Trace, filter, time, reuse_target, false>(views[n].first, views[1 - n].second, dt, *values);
                    }
                });
            }, std::forward<Args>(args)...);
        }

        template <Location site, typename Trace, Filter filter, CarrierTime time = CarrierTime::New>
            requires std::same_as<typename Trace::Domain, Domain>
        MapGroup<site> add_map_group() {
            using Map = MapGroup<site>;
            auto& group = groups.emplace_back();
            group.map_bytes = Map::byte_count;
            group.trace = [this](float dt, bool forward) {
                with_carrier<time>([&](auto... frames) {
                    auto* base = workspace.data();
                    const auto trace = [&](const auto&... rules) {
                        Trace::template map<TraceDirection::Backward, filter>(frames..., Map::template view<true>(base), rules..., dt, stream);
                        if (forward) Trace::template map<TraceDirection::Forward, filter>(frames..., Map::template view<true>(base + Map::byte_count), rules..., dt, stream);
                    };
                    if constexpr (periodic) trace();
                    else trace(passive_boundary);
                });
            };
            return {groups.size() - 1};
        }

        template <typename Op, bool reuse_target = false, Location site, typename Slots, typename... Args>
        void add_mapped(MapGroup<site> key, Slots& fields, Args&&... args) {
            using Map = MapGroup<site>;
            auto& group = groups[key.index];
            bind_views<site>(fields, [this, &group](auto views, auto values) {
                using FieldType = typename decltype(views[0].first)::FieldType;
                static_assert(FieldType::ReadView::Lattice::location == site);
                using Work = typename Op::template Workspace<FieldType, FieldType, reuse_target>;
                group.forward |= Op::corrected;
                group.work_bytes = std::max(group.work_bytes, Work::byte_count);
                group.fields.emplace_back([this, views, values](std::byte* scratch) {
                    const int n = state.current;
                    auto* base = workspace.data();
                    const auto backward = Map::template view<false>(base);
                    const auto apply = [&](const auto&... bc) {
                        if constexpr (Op::corrected) {
                            const auto forward = Map::template view<false>(base + Map::byte_count);
                            Work work(scratch);
                            Op::apply_mapped(views[n].first, views[1 - n].second, backward, forward, bc..., work, stream);
                        } else Op::apply_mapped(views[n].first, views[1 - n].second, backward, bc..., stream);
                    };
                    if constexpr (periodic) apply();
                    else {
                        prepare_texture(views[n]);
                        apply(passive_boundary, *values);
                    }
                });
            }, std::forward<Args>(args)...);
        }

        void prepare() {
            velocity_bytes = std::max(velocity_bytes, face_bytes);
            for (auto& group : groups) {
                if (group.fields.empty()) continue;
                group.offset = group.map_bytes * (group.forward ? 2 : 1);
                passive_bytes = std::max(passive_bytes, group.offset + group.work_bytes);
            }
            const auto bytes = std::max({velocity_bytes, projection_bytes, passive_bytes});
            workspace = cuda::make_buffer<std::byte>(stream, pool.as_ref(), bytes, cuda::no_init);
            setup();
        }

        template <InitialGuess guess = InitialGuess::Zero, typename Target = std::nullptr_t>
            requires (std::is_null_pointer_v<Target> || std::same_as<Target, Expansion>)
        void project_initial(const BoundaryValues<float>& values = {}, Target target = nullptr) {
            project(state.current, values, target, nullptr, guess, true, true);
        }

        template <typename Target = std::nullptr_t>
            requires (fixed && (std::is_null_pointer_v<Target> || std::same_as<Target, Expansion>))
        void advance_async(float dt, const BoundaryValues<float>& values = {}, Target target = nullptr) {
            advance(dt, values, target, nullptr, false);
        }

        template <typename Target = std::nullptr_t>
            requires (std::is_null_pointer_v<Target> || std::same_as<Target, Expansion>)
        void advance_checked(float dt, const BoundaryValues<float>& values = {}, Target target = nullptr) {
            advance(dt, values, target, nullptr, true);
        }

        template <typename Target = std::nullptr_t>
            requires (fixed && (std::is_null_pointer_v<Target> || std::same_as<Target, Expansion>))
        void advance_async_with_rhs(float dt, const BoundaryValues<float>& values, Potential& rhs, Target target = nullptr) {
            advance(dt, values, target, &rhs, false);
        }

        template <typename Target = std::nullptr_t>
            requires (std::is_null_pointer_v<Target> || std::same_as<Target, Expansion>)
        void advance_checked_with_rhs(float dt, const BoundaryValues<float>& values, Potential& rhs, Target target = nullptr) {
            advance(dt, values, target, &rhs, true);
        }

        void check() {
            if (inspect) inspect();
            else stream.sync();
        }

    private:
        struct Group {
            std::function<void(float, bool)> trace;
            std::vector<std::function<void(std::byte*)>> fields;
            std::size_t map_bytes{}, work_bytes{}, offset{};
            bool forward{};
        };

        cuda::device_memory_pool& pool;
        Buffer reports;
        std::optional<Pinned> pinned;
        std::size_t face_bytes{};
        InitialGuess step_guess = InitialGuess::Zero;
        std::function<void()> setup, inspect;
        std::function<void(float)> predict, predict_faces;
        std::function<void(int, Read, InitialGuess, std::uint64_t, bool)> solve;
        std::vector<std::function<void(float)>> fused;
        std::vector<Group> groups;

        template <InitialGuess guess, typename Work, typename Report, typename Bind>
        auto bind_iteration(Bind bind) {
            using Records = StepReports<Report>;
            constexpr auto offset = (Potential::Memory::byte_count + Work::alignment - 1) / Work::alignment * Work::alignment;
            projection_bytes = offset + Work::byte_count;
            step_guess = guess;
            pinned.emplace(cuda::make_pinned_buffer<std::byte>(stream, sizeof(Records), cuda::no_init));
            auto* host = reinterpret_cast<Records*>(pinned->data());
            Records* output;
            if constexpr (fixed) {
                reports = cuda::make_buffer<std::byte>(stream, pool.as_ref(), sizeof(Records), cuda::no_init);
                output = reinterpret_cast<Records*>(reports.data());
                const auto error = cudaMemsetAsync(output, 0, sizeof(Records), stream.get());
                if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
                inspect = [this, host, output] {
                    const auto copy = cudaMemcpyAsync(host, output, sizeof(Records), cudaMemcpyDeviceToHost, stream.get());
                    if (copy != cudaSuccess) throw std::runtime_error(cudaGetErrorString(copy));
                    stream.sync();
                    host->raise();
                };
            } else {
                *host = {};
                output = host;
                inspect = [this, host] {
                    stream.sync();
                    host->raise();
                };
            }
            setup = [this, bind, output] {
                const Work work(workspace.data() + offset);
                const auto zero = bind.template operator()<InitialGuess::Zero>(work, &output->latest);
                const auto existing = bind.template operator()<InitialGuess::Existing>(work, &output->latest);
                solve = [this, output, zero, existing](int slot, Read rhs, InitialGuess start, std::uint64_t number, bool checked) {
                    if (start == InitialGuess::Zero) zero.launch(zero.op, rhs, phi, stream);
                    else existing.launch(existing.op, rhs, phi, stream);
                    if constexpr (fixed) {
                        correct(slot, detail::StepStatus<Report>{output, number});
                        if (checked) inspect();
                    } else {
                        output->record(number);
                        output->raise();
                        correct(slot, nullptr);
                    }
                };
            };
            return output;
        }

        template <typename Status>
        void correct(int slot, Status status) {
            auto faces = state.face[slot].write_view();
            if constexpr (mac) projection.correct_faces(*op, faces, phi.read_view(), projection_values, stream, status);
            else projection.template correct_cells<transfer_order>(*op, state.cell[slot].write_view(), faces, phi.read_view(), projection_values, stream, status);
        }

        template <typename Target>
        void project(int slot, const BoundaryValues<float>& values, Target target, Potential* retained, InitialGuess guess, bool initial, bool checked) {
            projection_values = values;
            if constexpr (std::is_null_pointer_v<Target>) expansion.reset();
            else expansion = target;
            auto faces = state.face[slot].write_view();
            if constexpr (mac) projection.prepare_faces(faces, values, stream);
            else if (!initial && predict_faces) projection.prepare_faces(faces, values, stream);
            else projection.template reconstruct_faces<transfer_order>(state.cell[slot].read_view(), faces, values, stream);
            auto* data = retained ? retained->storage.buffer.data() : fft ? phi.storage.buffer.data() : reinterpret_cast<float*>(workspace.data());
            projection.build_rhs(*op, faces, Write{{data}}, values, stream, target);
            solve(slot, Read{{data}}, guess, submitted + !initial, checked);
        }

        template <typename Target>
        void advance(float dt, const BoundaryValues<float>& values, Target target, Potential* retained, bool checked) {
            const int next = 1 - state.current;
            predict(dt);
            if constexpr (!mac) if (predict_faces) predict_faces(dt);
            project(next, values, target, retained, step_guess, false, checked);
            for (const auto& field : fused) field(dt);
            for (const auto& group : groups) {
                if (group.fields.empty()) continue;
                group.trace(dt, group.forward);
                for (const auto& field : group.fields) field(workspace.data() + group.offset);
            }
            state.current = next;
            ++submitted;
        }

        template <Location... sites, typename Slots, typename Add, typename... Args>
        void bind_views(Slots& fields, const Add& add, Args&&... args) {
            const auto bind = [&](auto values, const auto&... textures) {
                static_assert(sizeof...(textures) <= 1);
                const auto pair = [](auto& field, const auto&... handles) {
                    using FieldType = std::remove_reference_t<decltype(field)>;
                    static_assert(std::same_as<typename FieldType::Domain, Domain> && FieldType::periodic == axes);
                    if constexpr (sizeof...(handles) == 0) return std::pair{field.read_view(), field.write_view()};
                    else return std::pair{TextureSource<FieldType>{field.read_view(), handles...}, field.write_view()};
                };
                const auto views = [&](int slot) {
                    using FieldType = std::remove_reference_t<decltype(fields[slot])>;
                    if constexpr (sizeof...(sites) == 1 && std::is_void_v<typename FieldType::ReadView::Lattice>) {
                        constexpr auto site = (sites, ...);
                        if constexpr (site == Location::FaceX || site == Location::EdgeX) return pair(fields[slot].x, textures[slot][0]...);
                        else if constexpr (site == Location::FaceY || site == Location::EdgeY) return pair(fields[slot].y, textures[slot][1]...);
                        else return pair(fields[slot].z, textures[slot][2]...);
                    } else return pair(fields[slot], textures[slot]...);
                };
                add(std::array{views(0), views(1)}, values);
            };
            if constexpr (periodic) bind(nullptr, args...);
            else {
                const auto bounded = [&](auto& values, const auto&... textures) { bind(&values, textures...); };
                bounded(std::forward<Args>(args)...);
            }
        }

        template <typename Views>
        void prepare_texture(const Views& views) const {
            if constexpr (requires { views.first.textures; }) {
                const auto fill = [&](auto field) {
                    using Value = typename decltype(field)::FieldType::Value;
                    passive_boundary.template extension<Value>().template fill_ghost<GhostRegion::Full>(field, BoundaryValues<Value>{}, stream);
                };
                if constexpr (std::is_void_v<typename Views::second_type::Lattice>) {
                    fill(views.second.x);
                    fill(views.second.y);
                    fill(views.second.z);
                } else fill(views.second);
            }
        }

        template <CarrierTime time, typename Launch>
        void with_carrier(const Launch& launch) {
            const int n = state.current;
            if constexpr (time == CarrierTime::Old) launch(state.face[n].read_view());
            else if constexpr (time == CarrierTime::New) launch(state.face[1 - n].read_view());
            else launch(state.face[n].read_view(), state.face[1 - n].read_view());
        }

        template <typename Op, typename Trace, Filter filter, CarrierTime time, bool reuse, bool velocity, typename Source, typename Target, typename... Values>
        void transport(Source src, Target dst, float dt, const Values&... values) {
            with_carrier<time>([&](auto... frames) {
                const auto apply = [&](const auto&... boundary) {
                    if constexpr (Op::corrected) {
                        using FieldType = typename Target::FieldType;
                        typename Op::template Workspace<FieldType, FieldType, reuse> work(workspace.data());
                        Op::template apply<Trace, filter>(src, dst, frames..., boundary..., work, dt, stream);
                    } else Op::template apply<Trace, filter>(src, dst, frames..., boundary..., dt, stream);
                };
                if constexpr (periodic) apply();
                else if constexpr (velocity) apply(velocity_boundary, values...);
                else apply(passive_boundary, values...);
            });
        }
    };
}
#endif
