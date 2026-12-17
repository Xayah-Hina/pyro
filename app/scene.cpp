module;
#include "simulation.cuh"
#include <pxr/base/gf/vec3d.h>
#include <pxr/base/gf/vec3i.h>
#include <pxr/usd/usd/attribute.h>
#include <pxr/usd/usd/primRange.h>
#include <pxr/usd/usd/relationship.h>
#include <pxr/usd/usd/stage.h>
#include <pxr/usd/usdGeom/camera.h>
#include <pxr/usd/usdGeom/metrics.h>
#include <pxr/usd/usdGeom/sphere.h>
#include <pxr/usd/usdGeom/xformCache.h>

module app.scene;

import std;

namespace pyro::app {
    namespace {
        template <typename T>
        T read_value(const pxr::UsdPrim& prim, const char* key) {
            T result;
            if (!prim) throw std::runtime_error(std::string("Missing USD prim for ") + key);
            if (!prim.GetAttribute(pxr::TfToken(key)).Get(&result)) throw std::runtime_error(prim.GetPath().GetString() + "." + key + " is missing or has the wrong type");
            return result;
        }

        std::string token(const pxr::UsdPrim& prim, const char* key) { return read_value<pxr::TfToken>(prim, key).GetString(); }

        void require_token(const pxr::UsdPrim& prim, const char* key, std::string_view supported) {
            const auto value = token(prim, key);
            if (value != supported) throw std::runtime_error(prim.GetPath().GetString() + "." + key + " unsupported: " + value);
        }

        pxr::SdfPath target(const pxr::UsdPrim& prim, const char* key) {
            pxr::SdfPathVector paths;
            if (!prim.GetRelationship(pxr::TfToken(key)).GetForwardedTargets(&paths) || paths.size() != 1) throw std::runtime_error(prim.GetPath().GetString() + "." + key + " requires one target");
            return paths.front();
        }

        Transport transport(const pxr::UsdPrim& prim) {
            const auto method = token(prim, "pyro:advection");
            require_token(prim, "pyro:trace", "midpoint");
            require_token(prim, "pyro:velocity_filter", "trilinear");
            const auto filter  = token(prim, "pyro:filter");
            const auto limiter = token(prim, "pyro:limiter");
            Transport scheme;
            if (method == "semi_lagrangian") scheme.method = AdvectionMethod::SemiLagrangian;
            else if (method == "maccormack") scheme.method = AdvectionMethod::MacCormack;
            else if (method == "bfecc") scheme.method = AdvectionMethod::BFECC;
            else throw std::runtime_error(prim.GetPath().GetString() + " unsupported advection: " + method);
            if (filter == "trilinear") scheme.filter = Filter::Trilinear;
            else if (filter == "catmull_rom") scheme.filter = Filter::CatmullRom;
            else throw std::runtime_error(prim.GetPath().GetString() + " unsupported filter: " + filter);
            if (limiter == "none") scheme.limiter = Limiter::None;
            else if (limiter == "clamp") scheme.limiter = Limiter::Clamp;
            else if (limiter == "revert") scheme.limiter = Limiter::Revert;
            else throw std::runtime_error(prim.GetPath().GetString() + " unsupported limiter: " + limiter);
            return scheme;
        }

        std::array<float, 3> vector3(const pxr::GfVec3d& v) { return {float(v[0]), float(v[1]), float(v[2])}; }
    }

    Scene Scene::read(const std::filesystem::path& path) {
        const auto bytes = std::filesystem::absolute(path).generic_u8string();
        const std::string identifier(bytes.begin(), bytes.end());
        const auto stage = pxr::UsdStage::Open(identifier);
        if (!stage) throw std::runtime_error("Cannot open USD stage: " + identifier);
        if (pxr::UsdGeomGetStageUpAxis(stage) != pxr::UsdGeomTokens->y || pxr::UsdGeomGetStageMetersPerUnit(stage) != 1.) throw std::runtime_error("Expected a Y-up stage in meters");
        const auto world = stage->GetDefaultPrim();
        if (!world) throw std::runtime_error("Missing USD defaultPrim in " + identifier);
        const auto domain = world.GetChild(pxr::TfToken("Domain"));
        Scene scene{};
        auto& config          = scene.simulation;
        auto& grid            = config.domain;
        const auto resolution = read_value<pxr::GfVec3i>(domain, "pyro:resolution");
        grid.resolution       = {resolution[0], resolution[1], resolution[2]};
        grid.origin           = vector3(read_value<pxr::GfVec3d>(domain, "pyro:origin"));
        grid.extent           = vector3(read_value<pxr::GfVec3d>(domain, "pyro:extent"));
        require_token(domain, "pyro:layout", "mac");
        require_token(domain, "pyro:precision", "fp32");
        require_token(domain, "pyro:storage", "linear");
        const auto boundary = token(domain, "pyro:boundary");
        if (boundary == "periodic") grid.periodic = true;
        else if (boundary == "box") {
            constexpr const char* faces[]{"x_low", "x_high", "y_low", "y_high", "z_low", "z_high"};
            for (unsigned i = 0; i < 6; ++i) {
                const auto name      = std::string("pyro:boundary:") + faces[i];
                const auto condition = token(domain, name.c_str());
                if (condition == "slip_wall") grid.boundaries[i] = BoundaryKind::SlipWall;
                else if (condition == "pressure_dirichlet") grid.boundaries[i] = BoundaryKind::PressureDirichlet;
                else if (condition == "normal_velocity") grid.boundaries[i] = BoundaryKind::NormalVelocity;
                else throw std::runtime_error(name + " unsupported: " + condition);
                if (grid.boundaries[i] != BoundaryKind::SlipWall) grid.values[i] = read_value<float>(domain, (name + ":value").c_str());
            }
        } else throw std::runtime_error("Unsupported boundary: " + boundary);

        const auto velocity = domain.GetChild(pxr::TfToken("Velocity"));
        require_token(domain, "pyro:integration", "euler");
        require_token(velocity, "pyro:initial", "zero");
        config.velocity = transport(velocity);
        config.dt       = float(read_value<double>(domain, "pyro:time_step"));
        scene.steps     = read_value<int>(domain, "pyro:steps");

        const auto pressure = domain.GetChild(pxr::TfToken("Pressure"));
        const auto method   = token(pressure, "pyro:solver");
        if (read_value<int>(pressure, "pyro:order") != 2) throw std::runtime_error("Expected second-order pressure");
        if (grid.periodic) {
            if (method == "fft") config.pressure.method = PressureMethod::FFT;
            else throw std::runtime_error("Unsupported periodic pressure solver: " + method);
        } else {
            if (method == "mgpcg") {
                config.pressure.method = PressureMethod::Mgpcg;
                require_token(pressure, "pyro:smoother", "weighted_jacobi");
                require_token(pressure, "pyro:interpolation", "trilinear");
            } else if (method == "cg") config.pressure.method = PressureMethod::Cg;
            else if (method == "diagonal_pcg") config.pressure.method = PressureMethod::DiagonalPcg;
            else throw std::runtime_error("Unsupported box pressure solver: " + method);
            require_token(pressure, "pyro:initial_guess", "existing");
            require_token(pressure, "pyro:reduction", "fp64");
            config.pressure.iterations = read_value<int>(pressure, "pyro:iterations");
        }

        pxr::SdfPathVector paths;
        const auto fields = domain.GetChild(pxr::TfToken("Fields"));
        for (const auto& prim : fields.GetChildren()) {
            require_token(prim, "pyro:initial", "zero");
            require_token(prim, "pyro:carrier", "new");
            auto& field     = config.fields.emplace_back();
            field.name      = prim.GetName().GetString();
            field.transport = transport(prim);
            if (prim.HasAttribute(pxr::TfToken("pyro:half_life"))) field.half_life = read_value<float>(prim, "pyro:half_life");
            paths.push_back(prim.GetPath());
        }

        const auto field_index = [&](const pxr::UsdPrim& prim, const char* key) {
            const auto path = target(prim, key);
            const auto it   = std::ranges::find(paths, path);
            if (it == paths.end()) throw std::runtime_error("Unknown scalar field: " + path.GetString());
            return static_cast<unsigned>(it - paths.begin());
        };
        if (const auto lift = domain.GetChild(pxr::TfToken("Buoyancy"))) config.buoyancy = BuoyancyConfig{field_index(lift, "pyro:smoke"), field_index(lift, "pyro:temperature"), read_value<float>(lift, "pyro:heat_lift"), read_value<float>(lift, "pyro:smoke_weight")};
        if (const auto term = domain.GetChild(pxr::TfToken("Confinement"))) config.confinement = read_value<float>(term, "pyro:strength");

        pxr::UsdGeomXformCache transforms;
        const auto world_to_domain = transforms.GetLocalToWorldTransform(domain).GetInverse();
        if (const auto emitters = world.GetChild(pxr::TfToken("Emitters"))) {
            for (const auto& emitter : emitters.GetChildren()) {
                const auto geometry = target(emitter, "pyro:geometry");
                const auto sphere   = pxr::UsdGeomSphere::Get(stage, geometry);
                if (!sphere) throw std::runtime_error("Expected a Sphere for " + geometry.GetString());
                const auto transform = transforms.GetLocalToWorldTransform(sphere.GetPrim()) * world_to_domain;
                const auto scale     = transform.GetRow3(0).GetLength();
                if (!transform.HasOrthogonalRows3() || std::abs(transform.GetRow3(1).GetLength() - scale) > 1.e-6 || std::abs(transform.GetRow3(2).GetLength() - scale) > 1.e-6) throw std::runtime_error("A sphere emitter requires uniform relative scale");
                const auto center = vector3(transform.ExtractTranslation());
                const auto radius = float(read_value<double>(sphere.GetPrim(), "radius") * scale);
                require_token(emitter, "pyro:falloff", "smoothstep");
                const auto width = read_value<float>(emitter, "pyro:width");
                for (const auto& term : emitter.GetChildren()) {
                    require_token(term, "pyro:mode", "add");
                    config.emitters.push_back({field_index(term, "pyro:field"), center, radius, width, read_value<float>(term, "pyro:rate")});
                }
            }
        }

        const auto view   = world.GetChild(pxr::TfToken("View"));
        scene.title       = world.GetDisplayName();
        scene.field       = field_index(view, "pyro:field");
        const auto camera = pxr::UsdGeomCamera::Get(stage, target(view, "pyro:camera"));
        if (!camera) throw std::runtime_error("View requires a Camera");
        const auto& prim = camera.GetPrim();
        require_token(prim, "projection", "perspective");
        const auto transform      = transforms.GetLocalToWorldTransform(prim) * world_to_domain;
        const auto look_at        = read_value<pxr::GfVec3d>(prim, "pyro:target");
        const auto offset         = transform.ExtractTranslation() - look_at;
        const double aperture     = read_value<float>(prim, "verticalAperture");
        const double focal_length = read_value<float>(prim, "focalLength");
        scene.camera              = {vector3(look_at), float(std::atan2(offset[0], offset[2])), float(std::atan2(offset[1], std::hypot(offset[0], offset[2]))), float(offset.GetLength()), float(360. * std::atan(.5 * aperture / focal_length) / std::numbers::pi)};
        return scene;
    }
}
