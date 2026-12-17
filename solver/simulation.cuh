#ifndef PYRO_SOLVER_SIMULATION_CUH
#define PYRO_SOLVER_SIMULATION_CUH
#include "config.cuh"
#include <cstdint>
#include <cuda_runtime_api.h>
#include <functional>

namespace pyro {
    struct FieldView {
        const void* data;
        cudaSurfaceObject_t surface;
        int row_stride, slice_stride;
        int3 lower, extent;
        Location site;
        Precision precision;
        Storage storage;
        int channels;
    };

    struct SimulationField {
        std::string name;
        std::function<FieldView()> read;
    };

    struct Metrics {
        std::vector<std::string> labels;
        std::vector<float> ms;
        std::uint64_t step{};
        double time{};
    };

    struct Simulation {
        cudaStream_t stream;
        std::array<unsigned char, 16> uuid;
        DomainGeometry domain;
        VectorLayout layout;
        Duration stop;
        std::vector<SimulationField> fields;
        Metrics metrics;
        std::function<void(Duration)> advance;
        std::function<void()> check;
        std::function<void()> collect;

        static void run(const SimulationConfig& config, bool profile, const std::function<void(Simulation&)>& execute);
    };
}
#endif
