module;
#include "simulation.cuh"

export module app.scene;

import std;

export namespace pyro::app {
    using ::pyro::DomainConfig;
    using ::pyro::Metrics;
    using ::pyro::Simulation;

    struct Camera {
        std::array<float, 3> target;
        float azimuth, elevation, distance, vertical_fov;
    };

    struct Scene {
        SimulationConfig simulation;
        Camera camera;
        std::string title;
        unsigned field, steps;

        static Scene read(const std::filesystem::path& path);
    };
}
