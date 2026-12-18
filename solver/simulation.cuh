#ifndef PYRO_SOLVER_SIMULATION_CUH
#define PYRO_SOLVER_SIMULATION_CUH
#include "grid/types.cuh"
#include "setup/config.cuh"
#include <array>
#include <cstdint>
#include <cuda/stream>
#include <cuda_runtime_api.h>
#include <functional>
#include <vector>

namespace pyro {
    struct FieldView {
        const void* data;
        cudaSurfaceObject_t surface;
        int row_stride, slice_stride;
        int3 lower;
        Location site;
        Precision precision;
        Storage storage;
        int channels;
    };

    struct Simulation {
        cuda::stream_ref stream;
        std::array<unsigned char, 16> uuid;
        DomainGeometry domain;
        VectorLayout layout;
        Duration stop;
        const int& current;
        std::vector<std::array<FieldView, 2>> fields;
        std::uint64_t step{};
        double time{};
        std::function<void(Duration)> advance;
        std::function<void()> check;

        Simulation(cuda::stream_ref stream, const cudaUUID_t& uuid, const SimulationConfig& config, const int& current);
        Simulation(const Simulation&)            = delete;
        Simulation& operator=(const Simulation&) = delete;
        Simulation(Simulation&&)                 = delete;
        Simulation& operator=(Simulation&&)      = delete;

        static void run(const SimulationConfig& config, const std::function<void(Simulation&)>& execute);
    };
}
#endif
