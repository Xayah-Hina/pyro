#ifndef PYRO_APP_SIMULATION_CUH
#define PYRO_APP_SIMULATION_CUH
#include "../numerics/transport_types.cuh"
#include <array>
#include <bitset>
#include <cstdint>
#include <cuda_runtime_api.h>
#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace pyro {
    struct Transport {
        AdvectionMethod method;
        Filter filter;
        Limiter limiter;

        constexpr bool operator==(const Transport&) const = default;
    };

    enum struct BoundaryKind { SlipWall, PressureDirichlet, NormalVelocity };
    enum struct PressureMethod { FFT, Mgpcg, Cg, DiagonalPcg };

    struct DomainConfig {
        std::array<int, 3> resolution;
        std::array<float, 3> origin, extent;
        bool periodic;
        std::array<BoundaryKind, 6> boundaries;
        std::array<float, 6> values;
    };

    struct PressureConfig {
        PressureMethod method;
        int iterations;
    };

    struct ScalarConfig {
        std::string name;
        Transport transport;
        std::optional<float> half_life;
    };

    struct BuoyancyConfig {
        unsigned smoke, temperature;
        float heat_lift, smoke_weight;
    };

    struct EmitterConfig {
        unsigned field;
        std::array<float, 3> center;
        float radius, width, rate;
    };

    struct SimulationConfig {
        DomainConfig domain;
        float dt;
        Transport velocity;
        PressureConfig pressure;
        std::vector<ScalarConfig> fields;
        std::optional<BuoyancyConfig> buoyancy;
        std::optional<float> confinement;
        std::vector<EmitterConfig> emitters;
    };

    struct Metrics {
        enum Stage { Simulation, Velocity, Forces, Pressure, Projection, Sources, Field };
        std::bitset<Field> active;
        std::vector<float> ms;
        std::uint64_t step{};
        double time{};
    };

    struct Simulation {
        cudaStream_t stream;
        std::array<unsigned char, 16> uuid;
        std::vector<std::array<const float*, 2>> fields;
        int current{};
        Metrics metrics;
        std::function<void(unsigned)> advance;
        std::function<void()> check;
        std::function<void()> collect;

        static void run(const SimulationConfig& config, bool profile, const std::function<void(Simulation&)>& execute);
    };
}
#endif
