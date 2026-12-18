module;
#include <cuda/devices>

export module scene;

import std;
export import simulation;

export namespace pyro {
    extern "C++" {
        void run_plume(cuda::device_ref device, const std::function<void(Simulation&)>& execute);
    }

    inline auto select_scene(std::wstring_view name) {
        if (name == L"plume") return run_plume;
        throw std::runtime_error("Unknown scene");
    }
}
