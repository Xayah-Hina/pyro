#ifndef PYRO_APP_CUDA_VOLUME_CUH
#define PYRO_APP_CUDA_VOLUME_CUH
#include <array>
#include <cstdint>
#include <functional>

namespace pyro {
    struct CudaVolume {
        enum struct Scene { Plume, Free, Prescribed, Unprojected };
        enum struct Format { Density, ScalarComparison };

        struct Target {
            void* memory;
            void* semaphore;
            uint64_t bytes;
        };

        struct Metrics {
            enum Stage { Simulation, Velocity, Forces, Pressure, Projection, Density, Temperature, Sources, Transfer, Count };
            std::array<float, Count> ms{};
            std::uint64_t step{};
            double time{};
        };

        using Publish = std::function<void(unsigned, uint64_t)>;
        using Loop    = std::function<void(const Publish&)>;

        Scene scene;
        unsigned size, default_steps;
        Format format;
        std::array<float, 3> origin, extent;
        std::array<unsigned char, 16> uuid;
        void (*run)(Target, const Loop&, Metrics*);

        static CudaVolume describe(Scene id, unsigned size);

    private:
        template <typename Case, Format kind>
        static void simulate(Target target, const Loop& loop, Metrics* metrics);
    };
}
#endif
