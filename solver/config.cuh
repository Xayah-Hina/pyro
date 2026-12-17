#ifndef PYRO_SOLVER_CONFIG_CUH
#define PYRO_SOLVER_CONFIG_CUH
#include "../core/types.cuh"
#include "../fluid/types.cuh"
#include "../grid/types.cuh"
#include "../numerics/types.cuh"
#include <algorithm>
#include <array>
#include <cmath>
#include <optional>
#include <string>
#include <type_traits>
#include <variant>
#include <vector>

namespace pyro {
    template <typename T>
    struct Track {
        struct Key {
            double time;
            T value;
        };
        T value{};
        std::vector<Key> keys;

        T at(double time) const {
            if (keys.empty()) return value;
            const auto hi = std::upper_bound(keys.begin(), keys.end(), time, [](double t, const Key& k) { return t < k.time; });
            if (hi == keys.begin()) return hi->value;
            const auto& lo = hi[-1];
            if (hi == keys.end()) return lo.value;
            const float u = float((time - lo.time) / (hi->time - lo.time));
            if constexpr (std::is_same_v<T, float>) return std::lerp(lo.value, hi->value, u);
            else {
                T result;
                for (unsigned i = 0; i < result.size(); ++i) result[i] = std::lerp(lo.value[i], hi->value[i], u);
                return result;
            }
        }
    };

    enum struct Shape { Sphere, Box, CylinderX, CylinderY, CylinderZ, Mask, Uniform };
    enum struct Phase { Stage, Final, After };
    enum struct Prediction { Reconstruct, Incremental, Independent };

    struct DomainGeometry {
        std::array<int, 3> resolution;
        std::array<float, 3> origin, extent;
    };

    struct FaceConfig {
        FlowCondition kind;
        float a, b;
        Track<float> value;
        Track<std::array<float, 3>> velocity;
    };

    struct DomainConfig {
        DomainGeometry geometry;
        PeriodicAxes axes;
        std::array<FaceConfig, 6> boundaries;
    };

    struct AdaptiveStep {
        Track<float> max_dt;
        float displacement, outflow;
    };

    using Duration = std::variant<unsigned, double>;

    struct TimeConfig {
        Integration integration;
        std::variant<Track<float>, AdaptiveStep> step;
        Duration stop;
        bool decay_first;
    };

    struct CharacteristicConfig {
        AdvectionMethod method;
        TraceMethod trace;
        int segments;
        Filter velocity_filter, filter;
        Limiter limiter;
        bool texture;
        CarrierTime carrier;
        constexpr bool operator==(const CharacteristicConfig&) const = default;
    };

    struct MomentumConfig {
        Reconstruction reconstruction;
        Slope slope;
        Convection form;
        constexpr bool operator==(const MomentumConfig&) const = default;
    };

    struct FluxConfig {
        MomentumConfig scheme;
        FaceIntegration faces;
        FluxLimit limit;
        int order;
        bool coupled;
        Integration integration;
        CarrierTime carrier;
        constexpr bool operator==(const FluxConfig&) const = default;
    };

    struct ImplicitConfig {
        KrylovMethod solver;
        Precision reduction;
        int iterations, restart;
    };

    struct DiffusionConfig {
        DiffusionMethod method;
        int order;
        std::optional<Splitting> splitting;
        Track<float> coefficient;
        std::optional<ImplicitConfig> implicit;
        std::array<Condition, 6> condition;
        std::array<float, 6> a, b;
        std::array<Track<float>, 6> values;
    };

    struct MultigridConfig {
        int levels;
        IntergridMethod interpolation;
        RelaxationMethod smoother;
        Precision reduction;
        int sweeps, coarse_steps;
        float omega;
    };

    struct KrylovConfig {
        KrylovMethod method;
        int restart;
        std::optional<MultigridConfig> multigrid;
    };

    struct ToleranceConfig {
        double absolute, relative;
        int interval;
    };

    struct IterationConfig {
        InitialGuess guess;
        Precision reduction;
        int iterations;
        std::optional<ToleranceConfig> tolerance;
        std::variant<KrylovConfig, MultigridConfig> algorithm;
    };

    using FaceCoefficients = std::array<std::vector<float>, 3>;

    struct PressureConfig {
        PoissonStencil stencil;
        std::variant<std::monostate, float, FaceCoefficients> coefficient;
        std::optional<IterationConfig> iteration;
        bool project_initial;
        InitialGuess first;
        std::vector<float> potential, expansion;
    };

    struct Geometry {
        Shape shape;
        Falloff falloff;
        Track<std::array<float, 3>> center, radii;
        Track<float> width;
        std::vector<float> mask;
    };

    struct GeometricInitial {
        Geometry geometry;
        std::vector<float> value;
    };

    using InitialConfig = std::variant<std::monostate, std::vector<float>, GeometricInitial, unsigned>;

    struct VelocityConfig {
        VelocityEvolution evolution;
        VectorLayout layout;
        Precision precision;
        Storage storage;
        bool packed;
        Prediction prediction;
        int transfer;
        InitialConfig initial;
        std::variant<std::monostate, CharacteristicConfig, MomentumConfig> transport;
        std::optional<DiffusionConfig> viscosity;
    };

    struct FieldConfig {
        std::string name;
        Location site;
        Precision precision;
        Storage storage;
        int channels;
        InitialConfig initial;
        std::variant<CharacteristicConfig, FluxConfig> transport;
        std::optional<Track<float>> half_life;
        Phase decay_phase;
        std::array<Track<std::array<float, 4>>, 6> exterior;
        std::optional<DiffusionConfig> diffusion;
    };

    struct BuoyancySpec {
        BuoyancyMode mode;
        ForceDirection direction;
        int order;
        constexpr bool operator==(const BuoyancySpec&) const = default;
    };

    struct BuoyancyConfig {
        BuoyancySpec spec;
        unsigned smoke, temperature;
        Track<float> heat_lift, smoke_weight;
        Track<std::array<float, 3>> up;
        Phase phase;
    };

    struct ConfinementConfig {
        Track<float> strength;
        float epsilon;
        std::optional<float> length;
        Phase phase;
    };

    struct EmitterConfig {
        unsigned field, geometry;
        SourceMode mode;
        Phase phase;
        Track<float> value, rate;
    };

    struct DriveConfig {
        unsigned geometry;
        VelocityMode mode;
        Phase phase;
        Track<std::array<float, 3>> value;
        Track<float> rate;
        std::vector<float> samples;
    };

    struct SimulationConfig {
        DomainConfig domain;
        TimeConfig time;
        VelocityConfig velocity;
        std::optional<PressureConfig> pressure;
        std::vector<FieldConfig> fields;
        std::optional<BuoyancyConfig> buoyancy;
        std::optional<ConfinementConfig> confinement;
        std::vector<Geometry> geometry;
        std::vector<EmitterConfig> emitters;
        std::vector<DriveConfig> drives;
    };
}
#endif
