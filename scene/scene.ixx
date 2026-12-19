module;
#include <cuda/devices>

export module scene;

import std;
export import simulation;

export namespace pyro {
    extern "C++" {
    void run_plume_mac(cuda::device_ref device, const std::function<void(Simulation&)>& execute);
    void run_plume_cell_vertex(cuda::device_ref device, const std::function<void(Simulation&)>& execute);
    }

    inline auto select_scene(std::wstring_view name) {
        if (name == L"plume_mac") return run_plume_mac;
        if (name == L"plume_cell_vertex") return run_plume_cell_vertex;
        throw std::runtime_error("Unknown scene");
    }
}
