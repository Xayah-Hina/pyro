module;
#include "../solver/config.cuh"

export module pyro.scene;

import std;

export namespace pyro::usd {
    struct Camera {
        std::array<float, 3> target;
        float azimuth, elevation, roll, distance, vertical_fov;
    };

    struct ViewConfig {
        Camera camera;
        std::string title;
        unsigned field, channel;
    };

    struct Scene {
        SimulationConfig simulation;
        ViewConfig view;
        static Scene read(const std::filesystem::path& path);
    };
}
