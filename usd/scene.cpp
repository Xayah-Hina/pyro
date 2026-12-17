module;
#include "../solver/config.cuh"
#include <pxr/base/gf/vec2f.h>
#include <pxr/base/gf/vec3d.h>
#include <pxr/base/gf/vec3f.h>
#include <pxr/base/gf/vec3i.h>
#include <pxr/base/gf/vec4f.h>
#include <pxr/base/vt/array.h>
#include <pxr/usd/usd/attribute.h>
#include <pxr/usd/usd/relationship.h>
#include <pxr/usd/usd/stage.h>
#include <pxr/usd/usdGeom/camera.h>
#include <pxr/usd/usdGeom/metrics.h>
#include <pxr/usd/usdGeom/xformCache.h>

module pyro.scene;

import std;

namespace pyro::usd {
    namespace {
        constexpr const char* faces[]{"x_low", "x_high", "y_low", "y_high", "z_low", "z_high"};

        template <typename T>
        T read_value(const pxr::UsdPrim& prim, const std::string& key, pxr::UsdTimeCode time) {
            T result;
            if (!prim) throw std::runtime_error("Missing USD prim for " + key);
            const auto attr = prim.GetAttribute(pxr::TfToken(key));
            if (time.IsDefault() && attr && attr.GetNumTimeSamples()) throw std::runtime_error(prim.GetPath().GetString() + "." + key + " must be static");
            if (!attr.HasAuthoredValueOpinion() || !attr.Get(&result, time)) throw std::runtime_error(prim.GetPath().GetString() + "." + key + " is missing or has the wrong type");
            return result;
        }

        template <typename T>
        T read_value(const pxr::UsdPrim& prim, const std::string& key) {
            return read_value<T>(prim, key, pxr::UsdTimeCode::Default());
        }

        std::string token(const pxr::UsdPrim& prim, const std::string& key) { return read_value<pxr::TfToken>(prim, key).GetString(); }

        template <typename T>
        T choice(const pxr::UsdPrim& prim, const std::string& key, std::initializer_list<std::pair<std::string_view, T>> options, const auto&... allowed) {
            const auto name = token(prim, key);
            for (const auto& [label, value] : options)
                if (label == name && (allowed(value) && ...)) return value;
            throw std::runtime_error(prim.GetPath().GetString() + "." + key + " unsupported: " + name);
        }

        pxr::SdfPath target(const pxr::UsdPrim& prim, const char* key) {
            pxr::SdfPathVector paths;
            if (!prim.GetRelationship(pxr::TfToken(key)).GetForwardedTargets(&paths) || paths.size() != 1) throw std::runtime_error(prim.GetPath().GetString() + "." + key + " requires one target");
            return paths.front();
        }

        std::array<float, 3> vector3(const auto& v) { return {float(v[0]), float(v[1]), float(v[2])}; }

        std::vector<float> samples(const pxr::UsdPrim& prim, const std::string& key) {
            const auto data = read_value<pxr::VtArray<float>>(prim, key);
            return {data.begin(), data.end()};
        }

        template <typename T>
        Track<T> track(const pxr::UsdPrim& prim, const std::string& key) {
            Track<T> result;
            const auto attr = prim.GetAttribute(pxr::TfToken(key));
            std::vector<double> times;
            if (attr) attr.GetTimeSamples(&times);
            const auto sample = [&](pxr::UsdTimeCode time) {
                if constexpr (std::same_as<T, std::array<float, 3>>) return vector3(read_value<pxr::GfVec3f>(prim, key, time));
                else if constexpr (std::same_as<T, std::array<float, 4>>) {
                    const int channels = read_value<int>(prim, "pyro:channels");
                    if (channels == 1) return T{read_value<float>(prim, key, time)};
                    if (channels == 2) {
                        const auto a = read_value<pxr::GfVec2f>(prim, key, time);
                        return T{a[0], a[1]};
                    }
                    const auto a = read_value<pxr::GfVec4f>(prim, key, time);
                    return T{a[0], a[1], a[2], a[3]};
                } else if (key == "pyro:dt" || key == "pyro:max_dt") return float(read_value<double>(prim, key, time));
                else return read_value<float>(prim, key, time);
            };
            if (times.empty()) result.value = sample(pxr::UsdTimeCode::Default());
            else {
                const double fps = prim.GetStage()->GetTimeCodesPerSecond();
                for (double t : times) result.keys.push_back({t / fps, sample(t)});
            }
            return result;
        }

        Integration integration(const pxr::UsdPrim& prim) { return choice<Integration>(prim, "pyro:integration", {{"euler", Integration::Euler}, {"midpoint", Integration::Midpoint}, {"ssprk2", Integration::SspRK2}, {"ssprk3", Integration::SspRK3}}); }

        Precision precision(const pxr::UsdPrim& prim, const char* key) { return choice<Precision>(prim, key, {{"fp32", Precision::Single}, {"fp64", Precision::Double}}); }

        Phase phase(const pxr::UsdPrim& prim, const char* key, bool velocity) {
            if (velocity) return choice<Phase>(prim, key, {{"stage", Phase::Stage}, {"final", Phase::Final}});
            return choice<Phase>(prim, key, {{"stage", Phase::Stage}, {"after", Phase::After}});
        }

        CharacteristicConfig characteristic(const pxr::UsdPrim& prim, CarrierTime carrier, Storage storage) {
            CharacteristicConfig t{};
            t.carrier         = carrier;
            const auto filter = [&](const char* key) { return choice<Filter>(prim, key, {{"nearest", Filter::Nearest}, {"trilinear", Filter::Trilinear}, {"catmull_rom", Filter::CatmullRom}, {"monotone_cubic", Filter::MonotoneCubic}}); };
            t.method          = choice<AdvectionMethod>(prim, "pyro:advection", {{"semi_lagrangian", AdvectionMethod::SemiLagrangian}, {"maccormack", AdvectionMethod::MacCormack}, {"bfecc", AdvectionMethod::BFECC}});
            t.trace           = choice<TraceMethod>(prim, "pyro:trace", {{"euler", TraceMethod::Euler}, {"midpoint", TraceMethod::Midpoint}, {"heun", TraceMethod::Heun}, {"kutta3", TraceMethod::Kutta3}, {"rk4", TraceMethod::RK4}});
            t.segments        = read_value<int>(prim, "pyro:segments");
            t.velocity_filter = filter("pyro:velocity_filter");
            t.filter          = filter("pyro:filter");
            t.limiter         = choice<Limiter>(prim, "pyro:limiter", {{"none", Limiter::None}, {"clamp", Limiter::Clamp}, {"revert", Limiter::Revert}});
            t.texture         = choice<bool>(prim, "pyro:sampling", {{"software", false}, {"texture", true}}, [&](bool texture) { return !texture || (storage == Storage::Array && t.filter == Filter::Trilinear); });
            return t;
        }

        MomentumConfig momentum(const pxr::UsdPrim& prim, bool velocity) {
            MomentumConfig t{};
            t.reconstruction = choice<Reconstruction>(prim, "pyro:reconstruction", {{"upwind", Reconstruction::Upwind}, {"central", Reconstruction::Central}, {"muscl", Reconstruction::Muscl}, {"ppm", Reconstruction::Ppm}, {"weno5_js", Reconstruction::Weno5JS}, {"weno5_z", Reconstruction::Weno5Z}});
            if (t.reconstruction == Reconstruction::Muscl || t.reconstruction == Reconstruction::Ppm) t.slope = choice<Slope>(prim, "pyro:slope", {{"unlimited", Slope::Unlimited}, {"minmod", Slope::Minmod}, {"mc", Slope::Mc}, {"van_leer", Slope::VanLeer}, {"superbee", Slope::Superbee}});
            t.form = choice<Convection>(prim, "pyro:form", {{"conservative", Convection::Conservative}, {"advective", Convection::Advective}, {"skew", Convection::Skew}}, [&](Convection form) { return !velocity || t.reconstruction == Reconstruction::Central || form == Convection::Conservative; });

            return t;
        }

        std::optional<DiffusionConfig> diffusion(const pxr::UsdPrim& owner, const char* name, bool velocity, bool allow_stage) {
            DiffusionConfig data{};
            const auto prim = owner.GetChild(pxr::TfToken(name));
            if (!read_value<bool>(prim, "pyro:enabled")) return std::nullopt;
            data.scheme.method = choice<DiffusionMethod>(prim, "pyro:method", {{"explicit", DiffusionMethod::Explicit}, {"backward_euler", DiffusionMethod::BackwardEuler}, {"crank_nicolson", DiffusionMethod::CrankNicolson}});
            const bool staged  = choice<bool>(prim, "pyro:placement", {{"stage", true}, {"split", false}}, [&](bool stage) { return !stage || (allow_stage && data.scheme.method == DiffusionMethod::Explicit); });
            if (!staged) data.scheme.splitting = choice<Splitting>(prim, "pyro:splitting", {{"lie", Splitting::Lie}, {"strang", Splitting::Strang}});
            data.coefficient = track<float>(prim, "pyro:coefficient");
            if (data.scheme.method != DiffusionMethod::Explicit) {
                auto& implicit     = data.scheme.implicit.emplace();
                implicit.solver    = choice<LinearMethod>(prim, "pyro:solver", {{"cg", LinearMethod::CG}, {"diagonal_pcg", LinearMethod::DiagonalPCG}, {"cached_diagonal_pcg", LinearMethod::CachedDiagonalPCG}});
                implicit.reduction = precision(prim, "pyro:reduction");
                data.iterations    = read_value<int>(prim, "pyro:iterations");
                data.restart       = read_value<int>(prim, "pyro:restart_interval");
            }
            if (!velocity)
                for (unsigned i = 0; i < 6; ++i) {
                    const auto key    = std::string("pyro:boundary:") + faces[i];
                    data.condition[i] = choice<Condition>(prim, key, {{"dirichlet", Condition::Dirichlet}, {"neumann", Condition::Neumann}, {"robin", Condition::Robin}});
                    if (data.condition[i] == Condition::Robin) {
                        data.a[i] = read_value<float>(prim, key + ":a");
                        data.b[i] = read_value<float>(prim, key + ":b");
                    }
                    data.values[i] = track<float>(prim, key + ":value");
                }
            return data;
        }

        Geometry geometry(const pxr::UsdPrim& owner, const pxr::UsdPrim& domain, const pxr::SdfPath& path) {
            Geometry g{};
            const auto prim = owner.GetStage()->GetPrimAtPath(path);
            const auto type = prim.GetTypeName().GetString();
            if (type == "Scope") {
                g.shape = Shape::Mask;
                g.mask  = samples(prim, "pyro:mask");
                return g;
            }
            if (type == "Sphere") g.shape = Shape::Sphere;
            else if (type == "Cube") g.shape = Shape::Box;
            else if (type == "Cylinder") g.shape = choice<Shape>(prim, "axis", {{"X", Shape::CylinderX}, {"Y", Shape::CylinderY}, {"Z", Shape::CylinderZ}});
            else throw std::runtime_error("Unsupported source geometry: " + path.GetString());
            g.falloff = choice<Falloff>(owner, "pyro:falloff", {{"hard", Falloff::Hard}, {"linear", Falloff::Linear}, {"smoothstep", Falloff::Smoothstep}});
            if (g.falloff != Falloff::Hard) g.width = track<float>(owner, "pyro:width");
            std::set<double> times;
            for (auto node : {prim, domain})
                for (; node && !node.IsPseudoRoot(); node = node.GetParent()) {
                    for (const auto& attr : node.GetAttributes()) {
                        const auto name = attr.GetName().GetString();
                        if (!name.starts_with("xformOp:") && name != "radius" && name != "height" && name != "size") continue;
                        std::vector<double> keys;
                        attr.GetTimeSamples(&keys);
                        times.insert(keys.begin(), keys.end());
                    }
                }
            const auto sample = [&](pxr::UsdTimeCode time) {
                pxr::UsdGeomXformCache cache(time);
                const auto m = cache.GetLocalToWorldTransform(prim) * cache.GetLocalToWorldTransform(domain).GetInverse();
                const auto s = std::array<float, 3>{float(m.GetRow3(0).GetLength()), float(m.GetRow3(1).GetLength()), float(m.GetRow3(2).GetLength())};
                std::array<float, 3> radii{};
                if (!m.HasOrthogonalRows3()) throw std::runtime_error("Sheared source geometry: " + path.GetString());
                if (g.shape != Shape::Sphere)
                    for (unsigned i = 0; i < 3; ++i)
                        if (std::abs(std::abs(m[i][i]) - s[i]) > 1.e-6) throw std::runtime_error("Expected axis-aligned geometry: " + path.GetString());
                if (g.shape == Shape::Box) {
                    const float half = float(.5 * read_value<double>(prim, "size", time));
                    for (unsigned i = 0; i < 3; ++i) radii[i] = half * s[i];
                } else {
                    const double r      = read_value<double>(prim, "radius", time);
                    const unsigned axis = g.shape == Shape::Sphere ? 3 : unsigned(g.shape) - unsigned(Shape::CylinderX);
                    for (unsigned i = 0; i < 3; ++i) radii[i] = float(s[i] * (i == axis ? .5 * read_value<double>(prim, "height", time) : r));
                    for (unsigned i = 0; i < 3; ++i)
                        if (i != axis && std::abs(s[i] - s[axis == 0 ? 1 : 0]) > 1.e-6) throw std::runtime_error("Non-circular source: " + path.GetString());
                }
                return std::pair{vector3(m.ExtractTranslation()), radii};
            };
            if (times.empty()) std::tie(g.center.value, g.radii.value) = sample(pxr::UsdTimeCode::Default());
            else
                for (const auto code : times) {
                    const double t    = code / owner.GetStage()->GetTimeCodesPerSecond();
                    const auto [p, r] = sample(code);
                    g.center.keys.push_back({t, p});
                    g.radii.keys.push_back({t, r});
                }
            return g;
        }
    }

    Scene Scene::read(const std::filesystem::path& path) {
        const auto bytes = std::filesystem::absolute(path).generic_u8string();
        const std::string identifier(bytes.begin(), bytes.end());
        const auto stage = pxr::UsdStage::Open(identifier);
        if (!stage) throw std::runtime_error("Cannot open USD stage: " + identifier);
        for (const auto* key : {"upAxis", "metersPerUnit", "timeCodesPerSecond"})
            if (!stage->HasAuthoredMetadata(pxr::TfToken(key))) throw std::runtime_error(std::string("Missing stage metadata: ") + key);
        if (pxr::UsdGeomGetStageUpAxis(stage) != pxr::UsdGeomTokens->y || pxr::UsdGeomGetStageMetersPerUnit(stage) != 1.) throw std::runtime_error("Expected a Y-up stage in meters");
        const auto world = stage->GetDefaultPrim();
        if (!world) throw std::runtime_error("Missing USD defaultPrim in " + identifier);
        const auto domain = world.GetChild(pxr::TfToken("Domain"));
        Scene scene{};
        auto& config             = scene.simulation;
        auto& grid               = config.domain;
        const auto n             = read_value<pxr::GfVec3i>(domain, "pyro:resolution");
        grid.geometry.resolution = {n[0], n[1], n[2]};
        grid.geometry.origin     = vector3(read_value<pxr::GfVec3d>(domain, "pyro:origin"));
        grid.geometry.extent     = vector3(read_value<pxr::GfVec3d>(domain, "pyro:extent"));
        const auto time          = domain.GetChild(pxr::TfToken("Time"));
        auto& clock              = config.time;
        clock.integration        = integration(time);
        if (choice<bool>(time, "pyro:mode", {{"fixed", false}, {"adaptive", true}})) {
            clock.step = AdaptiveStep{track<float>(time, "pyro:max_dt"), read_value<float>(time, "pyro:max_displacement"), read_value<float>(time, "pyro:max_outflow")};
        } else clock.step = track<float>(time, "pyro:dt");
        if (choice<bool>(time, "pyro:stop", {{"steps", false}, {"time", true}})) clock.stop = read_value<double>(time, "pyro:end_time");
        else clock.stop = unsigned(read_value<int>(time, "pyro:steps"));
        clock.decay_first   = choice<bool>(time, "pyro:update_order", {{"decay_then_sources", true}, {"sources_then_decay", false}});
        const auto velocity = domain.GetChild(pxr::TfToken("Velocity"));
        auto& v             = config.velocity;
        v.layout            = choice<VectorLayout>(velocity, "pyro:layout", {{"mac", VectorLayout::MAC}, {"cell", VectorLayout::Cell}});
        const auto format   = []<typename Spec>(const pxr::UsdPrim& prim, Spec& spec) {
            spec.precision = choice<Precision>(prim, "pyro:precision", {{"fp32", Precision::Single}, {"fp16", Precision::Half}}, [](Precision p) { return !std::same_as<Spec, VelocityConfig> || p == Precision::Single; });
            spec.storage   = choice<Storage>(prim, "pyro:storage", {{"linear", Storage::Linear}, {"aligned32", Storage::Aligned32}, {"aligned128", Storage::Aligned128}, {"array", Storage::Array}}, [](Storage s) { return !std::same_as<Spec, VelocityConfig> || s != Storage::Array; });
        };
        format(velocity, v);
        if (v.layout == VectorLayout::Cell) {
            v.packed     = read_value<bool>(velocity, "pyro:packed");
            v.prediction = choice<Prediction>(velocity, "pyro:face_prediction", {{"reconstruct", Prediction::Reconstruct}, {"incremental", Prediction::Incremental}, {"independent", Prediction::Independent}});
        }
        if (choice<bool>(velocity, "pyro:transport", {{"characteristic", false}, {"flux", true}}, [&](bool flux) { return flux || clock.integration == Integration::Euler || clock.integration == Integration::Midpoint; })) v.transport = momentum(velocity, true);
        else v.transport = characteristic(velocity, CarrierTime::Old, v.storage);
        for (unsigned i = 0; i < 6; ++i) {
            auto& f        = grid.boundaries[i];
            const auto key = std::string("pyro:boundary:") + faces[i];
            f.kind         = choice<FlowCondition>(domain, key, {{"slip_wall", FlowCondition::SlipWall}, {"normal_velocity", FlowCondition::NormalVelocity}, {"pressure_dirichlet", FlowCondition::PressureDirichlet}, {"pressure_neumann", FlowCondition::PressureNeumann}, {"pressure_robin", FlowCondition::PressureRobin}});
            if (f.kind == FlowCondition::SlipWall) continue;
            if (f.kind == FlowCondition::PressureRobin) {
                f.a = read_value<float>(domain, key + ":a");
                f.b = read_value<float>(domain, key + ":b");
            }
            f.value    = track<float>(domain, key + ":value");
            f.velocity = track<std::array<float, 3>>(velocity, std::string("pyro:exterior:") + faces[i]);
        }
        v.viscosity            = diffusion(velocity, "Viscosity", true, true);
        const auto p           = domain.GetChild(pxr::TfToken("Pressure"));
        auto& pressure         = config.pressure;
        const auto coefficient = token(p, "pyro:coefficient");
        if (coefficient == "constant") pressure.coefficient = read_value<float>(p, "pyro:beta");
        else if (coefficient == "faces") {
            auto& beta = pressure.coefficient.emplace<FaceCoefficients>();
            for (unsigned i = 0; i < 3; ++i) beta[i] = samples(p, std::string("pyro:beta:") + "xyz"[i]);
        } else if (coefficient != "unit") throw std::runtime_error("Unsupported pressure coefficient: " + coefficient);
        const auto expansion = token(p, "pyro:expansion");
        if (expansion == "constant") pressure.expansion = read_value<float>(p, "pyro:expansion_rate");
        else if (expansion == "field") pressure.expansion = samples(p, "pyro:expansion_values");
        else if (expansion != "none") throw std::runtime_error("Unsupported expansion: " + expansion);
        const auto guess = [&](const char* key) { return choice<InitialGuess>(p, key, {{"zero", InitialGuess::Zero}, {"existing", InitialGuess::Existing}}); };
        pressure.guess   = guess("pyro:initial_guess");
        if (read_value<bool>(p, "pyro:project_initial")) pressure.initial_projection = guess("pyro:first_guess");
        if (pressure.initial_projection.value_or(pressure.guess) == InitialGuess::Existing) pressure.potential = samples(p, "pyro:potential");
        auto& scheme        = pressure.scheme;
        scheme.method       = choice<LinearMethod>(p, "pyro:solver", {{"cg", LinearMethod::CG}, {"diagonal_pcg", LinearMethod::DiagonalPCG}, {"cached_diagonal_pcg", LinearMethod::CachedDiagonalPCG}, {"mgpcg", LinearMethod::MGPCG}, {"mg", LinearMethod::Multigrid}});
        scheme.reduction    = precision(p, "pyro:reduction");
        pressure.iterations = read_value<int>(p, scheme.method == LinearMethod::Multigrid ? "pyro:cycles" : "pyro:iterations");
        if (choice<bool>(p, "pyro:control", {{"fixed", false}, {"tolerance", true}})) pressure.tolerance = ToleranceConfig{read_value<double>(p, "pyro:absolute_tolerance"), read_value<double>(p, "pyro:relative_tolerance"), read_value<int>(p, "pyro:check_interval")};
        if (scheme.method != LinearMethod::Multigrid) pressure.restart = read_value<int>(p, "pyro:restart_interval");
        if (scheme.method == LinearMethod::Multigrid || scheme.method == LinearMethod::MGPCG) {
            auto& m               = scheme.multigrid.emplace();
            const auto mg         = p.GetChild(pxr::TfToken("Multigrid"));
            m.levels              = read_value<int>(mg, "pyro:levels");
            m.interpolation       = choice<IntergridMethod>(mg, "pyro:interpolation", {{"constant", IntergridMethod::PiecewiseConstant}, {"trilinear", IntergridMethod::Trilinear}});
            m.smoother            = choice<RelaxationMethod>(mg, "pyro:smoother", {{"weighted_jacobi", RelaxationMethod::WeightedJacobi}, {"red_black_gs", RelaxationMethod::RedBlackGaussSeidel}, {"red_black_sor", RelaxationMethod::RedBlackSOR}});
            m.reduction           = scheme.method == LinearMethod::MGPCG ? precision(mg, "pyro:reduction") : scheme.reduction;
            pressure.sweeps       = read_value<int>(mg, "pyro:sweeps");
            pressure.coarse_steps = read_value<int>(mg, "pyro:coarse_steps");
            if (m.smoother != RelaxationMethod::RedBlackGaussSeidel) pressure.omega = read_value<float>(mg, "pyro:omega");
        }
        const auto fields = domain.GetChild(pxr::TfToken("Fields"));
        pxr::SdfPathVector paths;
        for (const auto& prim : fields.GetChildren()) paths.push_back(prim.GetPath());
        const auto field_index = [&](const pxr::UsdPrim& prim, const char* key) {
            const auto path = target(prim, key);
            const auto it   = std::ranges::find(paths, path);
            if (it == paths.end()) throw std::runtime_error("Unknown field reference: " + path.GetString());
            return unsigned(it - paths.begin());
        };
        std::map<pxr::SdfPath, unsigned> masks;
        const auto geometry_index = [&](const pxr::UsdPrim& owner) {
            const auto path = target(owner, "pyro:geometry");
            if (const auto it = masks.find(path); it != masks.end()) return it->second;
            const auto id = unsigned(config.geometry.size());
            if (config.geometry.emplace_back(geometry(owner, domain, path)).shape == Shape::Mask) masks.emplace(path, id);
            return id;
        };
        const auto initial = [&](const pxr::UsdPrim& prim, InitialConfig& init, int channels) {
            const auto method = token(prim, "pyro:initial");
            if (method == "zero") return;
            if (method == "field") {
                if (channels == 3) throw std::runtime_error("Velocity requires vector initial data");
                init = field_index(prim, "pyro:initial_field");
                return;
            }
            if (method == "samples") init = samples(prim, "pyro:initial_values");
            else {
                if (method != "geometry" && method != "constant") throw std::runtime_error("Unsupported initial condition: " + method);
                std::array<float, 4> values{};
                if (channels == 1) values[0] = read_value<float>(prim, "pyro:initial_value");
                else if (channels == 3) {
                    const auto v = read_value<pxr::GfVec3f>(prim, "pyro:initial_value");
                    values       = {v[0], v[1], v[2]};
                } else {
                    const auto data = samples(prim, "pyro:initial_values");
                    if (int(data.size()) != channels) throw std::runtime_error("Initial channel count mismatch");
                    std::copy(data.begin(), data.end(), values.begin());
                }
                if (method == "geometry") init = GeometricInitial{geometry_index(prim), values};
                else init = values;
            }
        };
        initial(velocity, v.initial, 3);
        for (const auto& prim : fields.GetChildren()) {
            auto& field = config.fields.emplace_back();
            field.name  = prim.GetName().GetString();
            field.site  = choice<Location>(prim, "pyro:location", {{"cell", Location::Cell}, {"face_x", Location::FaceX}, {"face_y", Location::FaceY}, {"face_z", Location::FaceZ}, {"edge_x", Location::EdgeX}, {"edge_y", Location::EdgeY}, {"edge_z", Location::EdgeZ}, {"vertex", Location::Vertex}});
            format(prim, field);
            field.channels = read_value<int>(prim, "pyro:channels");
            initial(prim, field.initial, field.channels);
            const bool flux    = choice<bool>(prim, "pyro:transport", {{"characteristic", false}, {"flux", true}});
            const bool coupled = flux && read_value<bool>(prim, "pyro:coupled");
            const auto carrier = coupled ? CarrierTime::Old : choice<CarrierTime>(prim, "pyro:carrier", {{"old", CarrierTime::Old}, {"new", CarrierTime::New}, {"interpolated", CarrierTime::Interpolated}, {"midpoint", CarrierTime::Midpoint}}, [&](CarrierTime time) { return (!flux || time != CarrierTime::Interpolated) && (clock.integration == Integration::Midpoint || time != CarrierTime::Midpoint); });
            if (flux) {
                auto& t   = field.transport.emplace<FluxConfig>();
                t.coupled = coupled;
                t.carrier = carrier;
                if (!coupled) t.integration = integration(prim);
                t.scheme = momentum(prim, false);
                t.limit  = choice<FluxLimit>(prim, "pyro:limiter", {{"none", FluxLimit::None}, {"positive", FluxLimit::Positive}, {"bounded", FluxLimit::Bounded}}, [&](FluxLimit limit) { return limit == FluxLimit::None || (t.scheme.form == Convection::Conservative && (coupled ? clock.integration : t.integration) != Integration::Midpoint); });
            } else field.transport = characteristic(prim, carrier, field.storage);
            if (choice<bool>(prim, "pyro:dissipation", {{"none", false}, {"exponential", true}})) {
                field.half_life   = track<float>(prim, "pyro:half_life");
                field.decay_phase = phase(prim, "pyro:decay_phase", false);
            }
            for (unsigned i = 0; i < 6; ++i)
                if (grid.boundaries[i].kind != FlowCondition::SlipWall) field.exterior[i] = track<std::array<float, 4>>(prim, std::string("pyro:exterior:") + faces[i]);
            field.diffusion = diffusion(prim, "Diffusion", false, coupled);
        }
        const auto lift = domain.GetChild(pxr::TfToken("Buoyancy"));
        if (read_value<bool>(lift, "pyro:enabled")) {
            auto& b          = config.buoyancy.emplace();
            b.spec.mode      = choice<BuoyancyMode>(lift, "pyro:mode", {{"combined", BuoyancyMode::Combined}, {"smoke", BuoyancyMode::Smoke}, {"temperature", BuoyancyMode::Temperature}});
            b.spec.direction = choice<ForceDirection>(lift, "pyro:direction", {{"x", ForceDirection::X}, {"y", ForceDirection::Y}, {"z", ForceDirection::Z}, {"vector", ForceDirection::Vector}});
            b.phase          = phase(lift, "pyro:phase", true);
            if (b.spec.direction == ForceDirection::Vector) b.up = track<std::array<float, 3>>(lift, "pyro:up");
            if (b.spec.mode != BuoyancyMode::Temperature) {
                b.smoke        = field_index(lift, "pyro:smoke");
                b.smoke_weight = track<float>(lift, "pyro:smoke_weight");
            }
            if (b.spec.mode != BuoyancyMode::Smoke) {
                b.temperature = field_index(lift, "pyro:temperature");
                b.heat_lift   = track<float>(lift, "pyro:heat_lift");
            }
        }
        const auto term = domain.GetChild(pxr::TfToken("Confinement"));
        if (read_value<bool>(term, "pyro:enabled")) {
            auto& c    = config.confinement.emplace();
            c.strength = track<float>(term, "pyro:strength");
            c.epsilon  = read_value<float>(term, "pyro:epsilon");
            if (choice<bool>(term, "pyro:reference_length", {{"cell", false}, {"constant", true}})) c.length = read_value<float>(term, "pyro:length");
            c.phase = phase(term, "pyro:phase", true);
        }
        const auto emitters = world.GetChild(pxr::TfToken("Emitters"));
        if (read_value<bool>(emitters, "pyro:enabled"))
            for (const auto& emitter : emitters.GetChildren()) {
                const auto index = geometry_index(emitter);
                for (const auto& op : emitter.GetChildren()) {
                    if (target(op, "pyro:field") == velocity.GetPath()) {
                        auto& drive    = config.drives.emplace_back();
                        drive.geometry = index;
                        drive.mode     = choice<VelocityMode>(op, "pyro:mode", {{"acceleration", VelocityMode::Acceleration}, {"target", VelocityMode::Target}, {"set", VelocityMode::Set}});
                        drive.phase    = phase(op, "pyro:phase", true);
                        if (drive.mode == VelocityMode::Target) drive.rate = track<float>(op, "pyro:rate");
                        if (choice<bool>(op, "pyro:input", {{"uniform", false}, {"samples", true}})) drive.samples = samples(op, "pyro:values");
                        else drive.value = track<std::array<float, 3>>(op, "pyro:value");
                    } else {
                        auto& src    = config.emitters.emplace_back();
                        src.geometry = index;
                        src.field    = field_index(op, "pyro:field");
                        src.phase    = phase(op, "pyro:phase", false);
                        src.mode     = choice<SourceMode>(op, "pyro:mode", {{"add", SourceMode::Add}, {"replace", SourceMode::Replace}, {"maximum", SourceMode::Maximum}, {"minimum", SourceMode::Minimum}, {"relax", SourceMode::Relax}, {"multiply", SourceMode::Multiply}});
                        src.value    = track<float>(op, src.mode == SourceMode::Add || src.mode == SourceMode::Multiply ? "pyro:rate" : "pyro:value");
                        if (src.mode == SourceMode::Relax) src.rate = track<float>(op, "pyro:rate");
                    }
                }
            }
        pxr::UsdGeomXformCache transforms;
        const auto world_to_domain = transforms.GetLocalToWorldTransform(domain).GetInverse();
        const auto view            = world.GetChild(pxr::TfToken("View"));
        scene.view.title           = world.GetDisplayName();
        scene.view.field           = field_index(view, "pyro:field");
        if (config.fields[scene.view.field].channels > 1) scene.view.channel = unsigned(read_value<int>(view, "pyro:channel"));
        const auto camera = pxr::UsdGeomCamera::Get(stage, target(view, "pyro:camera"));
        if (!camera) throw std::runtime_error("View requires a Camera");
        const auto& prim = camera.GetPrim();
        if (token(prim, "projection") != "perspective") throw std::runtime_error("Expected perspective camera");
        const auto transform      = transforms.GetLocalToWorldTransform(prim) * world_to_domain;
        const auto back           = transform.GetRow3(2).GetNormalized();
        const auto right          = transform.GetRow3(0).GetNormalized();
        const auto up             = transform.GetRow3(1).GetNormalized();
        const auto distance       = read_value<float>(prim, "focusDistance");
        const auto target         = transform.ExtractTranslation() - back * distance;
        const double horizontal   = std::hypot(back[0], back[2]);
        const double azimuth      = horizontal > 1.e-10 ? std::atan2(back[0], back[2]) : std::atan2(-right[2], right[0]);
        const double roll         = horizontal > 1.e-10 ? std::atan2(right[1], up[1]) : 0.;
        const double aperture     = read_value<float>(prim, "verticalAperture");
        const double focal_length = read_value<float>(prim, "focalLength");
        scene.view.camera         = {vector3(target), float(azimuth), float(std::atan2(back[1], horizontal)), float(roll), distance, float(360. * std::atan(.5 * aperture / focal_length) / std::numbers::pi)};
        return scene;
    }
}
