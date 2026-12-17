#ifndef PYRO_SOLVER_CONFIG_CUH
#define PYRO_SOLVER_CONFIG_CUH
#include "solver/core/types.cuh"
#include "solver/fluid/types.cuh"
#include "solver/grid/types.cuh"
#include "solver/numerics/types.cuh"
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
        FluxLimit limit;
        bool coupled;
        Integration integration;
        CarrierTime carrier;
        constexpr bool operator==(const FluxConfig&) const = default;
    };

    struct ImplicitScheme {
        LinearMethod solver;
        Precision reduction;
        constexpr bool operator==(const ImplicitScheme&) const = default;
    };

    struct DiffusionScheme {
        DiffusionMethod method{};
        std::optional<Splitting> splitting;
        std::optional<ImplicitScheme> implicit;
        constexpr bool operator==(const DiffusionScheme&) const = default;
    };

    struct DiffusionConfig {
        DiffusionScheme scheme;
        Track<float> coefficient;
        int iterations, restart;
        std::array<Condition, 6> condition;
        std::array<float, 6> a, b;
        std::array<Track<float>, 6> values;
    };

    struct MultigridScheme {
        int levels;
        IntergridMethod interpolation;
        RelaxationMethod smoother;
        Precision reduction;
        constexpr bool operator==(const MultigridScheme&) const = default;
    };

    struct PressureScheme {
        LinearMethod method;
        Precision reduction;
        std::optional<MultigridScheme> multigrid;
        constexpr bool operator==(const PressureScheme&) const = default;
    };

    struct ToleranceConfig {
        double absolute, relative;
        int interval;
    };

    using FaceCoefficients = std::array<std::vector<float>, 3>;

    struct PressureConfig {
        std::variant<std::monostate, float, FaceCoefficients> coefficient;
        PressureScheme scheme;
        std::optional<InitialGuess> initial_projection;
        InitialGuess guess;
        int iterations, restart;
        std::optional<ToleranceConfig> tolerance;
        int sweeps, coarse_steps;
        float omega;
        std::vector<float> potential;
        std::variant<std::monostate, float, std::vector<float>> expansion;
    };

    struct Geometry {
        Shape shape;
        Falloff falloff;
        Track<std::array<float, 3>> center, radii;
        Track<float> width;
        std::vector<float> mask;
    };

    struct GeometricInitial {
        unsigned geometry;
        std::array<float, 4> value;
    };

    using InitialConfig = std::variant<std::array<float, 4>, std::vector<float>, GeometricInitial, unsigned>;

    struct VelocityConfig {
        VectorLayout layout;
        Precision precision;
        Storage storage;
        bool packed;
        Prediction prediction;
        InitialConfig initial;
        std::variant<CharacteristicConfig, MomentumConfig> transport;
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
        std::optional<std::vector<float>> samples;
    };

    struct SimulationConfig {
        DomainConfig domain;
        TimeConfig time;
        VelocityConfig velocity;
        PressureConfig pressure;
        std::vector<FieldConfig> fields;
        std::optional<BuoyancyConfig> buoyancy;
        std::optional<ConfinementConfig> confinement;
        std::vector<Geometry> geometry;
        std::vector<EmitterConfig> emitters;
        std::vector<DriveConfig> drives;
    };
}
#endif
