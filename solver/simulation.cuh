#ifndef PYRO_SOLVER_SIMULATION_CUH
#define PYRO_SOLVER_SIMULATION_CUH
#include "grid/types.cuh"
#include "step/types.cuh"
#include <algorithm>
#include <array>
#include <concepts>
#include <cstdint>
#include <cuda/buffer>
#include <cuda/stream>
#include <cuda_runtime_api.h>
#include <functional>
#include <limits>
#include <variant>

namespace pyro {
    using Duration = std::variant<unsigned, double>;

    struct DomainGeometry {
        std::array<int, 3> resolution;
        std::array<float, 3> origin, extent;
    };

    enum struct Precision { Single, Half };

    struct FieldView {
        const void* data{};
        cudaSurfaceObject_t surface{};
        int row_stride{}, slice_stride{};
        int3 lower;
        Location site;
        Precision precision;
        Storage storage;
        int channels;
    };

    struct Simulation {
        cuda::stream_ref stream;
        DomainGeometry domain;
        VectorLayout layout;
        Duration stop;
        const int& current;
        std::array<FieldView, 2> output;
        const std::uint64_t& step;
        double time{};
        std::function<void(Duration)> advance;
        std::function<void()> check;

        Simulation(const Simulation&)            = delete;
        Simulation& operator=(const Simulation&) = delete;
        Simulation(Simulation&&)                 = delete;
        Simulation& operator=(Simulation&&)      = delete;

        template <typename Solver, typename Slots, typename Interval, typename Boundary, typename Target>
        static void run(Solver& solver, const Slots& field, Duration stop, Interval interval, const Boundary& boundary, Target target, const std::function<void(Simulation&)>& execute) {
            constexpr auto n = Solver::Domain::resolution;
            constexpr auto o = Solver::Domain::origin;
            constexpr auto e = Solver::Domain::physical_extent;
            auto& execution  = solver.execution;
            Simulation simulation{execution.stream, {{n.x, n.y, n.z}, {o.x, o.y, o.z}, {e.x, e.y, e.z}}, Solver::Velocity::vector_layout, stop, solver.state.current, execution.submitted};

            using F = typename Slots::Field;
            static_assert(std::same_as<typename F::Domain, typename Solver::Domain>);
            for (int i = 0; i < 2; ++i) {
                auto& view      = simulation.output[i];
                view.lower      = F::GhostLayers::lower;
                view.site       = F::location;
                view.precision  = sizeof(typename F::Format::Element) == sizeof(typename F::Value) ? Precision::Single : Precision::Half;
                view.storage    = F::layout;
                view.channels   = sizeof(typename F::Value) / sizeof(float);
                const auto read = field[i].read_view();
                if constexpr (F::layout == Storage::Array) view.surface = read.memory.surface;
                else {
                    view.row_stride   = F::Memory::stride_y;
                    view.slice_stride = F::Memory::stride_z;
                    view.data         = read.memory.data;
                }
            }

            auto readback      = cuda::make_pinned_buffer<decltype(execution.failure)>(execution.stream, Solver::fixed ? 1 : 0, decltype(execution.failure){});
            simulation.advance = [&](Duration duration) {
                const auto* steps    = std::get_if<unsigned>(&duration);
                const unsigned count = steps ? *steps : std::numeric_limits<unsigned>::max();
                const double end     = steps ? std::numeric_limits<double>::infinity() : std::get<double>(duration);
                auto& time           = simulation.time;
                for (unsigned i = 0; i < count && time < end; ++i) {
                    const double remaining = end - time;
                    const auto requested   = [&] {
                        if constexpr (std::invocable<Interval&, double, double>) return interval(time, remaining);
                        else return interval;
                    }();
                    const auto dt             = static_cast<float>(std::min(double(requested), remaining));
                    constexpr auto submission = Solver::fixed ? Submission::Async : Submission::Checked;
                    solver.template advance<submission>({time, dt}, boundary, target);
                    time = !steps && dt == static_cast<float>(remaining) ? end : time + dt;
                }
                if constexpr (Solver::fixed) execution.copy_status_async(*readback.data());
            };
            simulation.check = [&] {
                execution.stream.sync();
                if constexpr (Solver::fixed) readback.data()->raise();
                else execution.failure.raise();
            };

            execute(simulation);
        }

    private:
        Simulation(cuda::stream_ref stream, DomainGeometry domain, VectorLayout layout, Duration stop, const int& current, const std::uint64_t& step)
            : stream(stream),
              domain(domain),
              layout(layout),
              stop(stop),
              current(current),
              step(step) {}
    };
}
#endif
