#ifndef PYRO_SOLVER_CORE_TIMING_CUH
#define PYRO_SOLVER_CORE_TIMING_CUH
#include <cstddef>
#include <cuda/stream>
#include <cuda_runtime.h>
#include <stdexcept>
#include <vector>

namespace pyro {
    template <typename Label>
    struct Timing {
        struct Record {
            Label label;
            unsigned index;
            int start, end;
            float ms;
        };

        std::vector<Record> records;

        explicit Timing(cuda::stream_ref stream, int capacity)
            : stream(stream),
              events(2 * capacity) {
            records.reserve(capacity);
            try {
                for (auto& event : events) check(cudaEventCreate(&event));
            } catch (...) {
                for (const auto event : events)
                    if (event) cudaEventDestroy(event);
                throw;
            }
        }

        Timing(const Timing&)            = delete;
        Timing& operator=(const Timing&) = delete;

        ~Timing() {
            for (const auto event : events) cudaEventDestroy(event);
        }

        int begin(Label label, unsigned index) {
            const int id = static_cast<int>(records.size());
            records.push_back({label, index, mark(), -1, 0.f});
            return id;
        }

        void end(int id) { records[id].end = mark(); }

        void collect(bool wait) {
            if (!used) return;
            if (wait) check(cudaEventSynchronize(events[used - 1]));
            for (auto& row : records) check(cudaEventElapsedTime(&row.ms, events[row.start], events[row.end]));
        }

        void reset() {
            used = 0;
            records.clear();
        }

    private:
        cuda::stream_ref stream;
        std::vector<cudaEvent_t> events;
        int used{};

        static void check(cudaError_t status) {
            if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
        }

        int mark() {
            if (static_cast<std::size_t>(used) == events.size()) {
                events.push_back(nullptr);
                check(cudaEventCreate(&events.back()));
            }
            check(cudaEventRecord(events[used], stream.get()));
            return used++;
        }
    };
}
#endif
