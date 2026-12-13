#include "fluid/advection.cuh"
#include "fluid/diagnostics.cuh"
#include "fluid/projection.cuh"
#include "fluid/step.cuh"
#include "grid/boundary.cuh"
#include "grid/vector_field.cuh"
#include "numerics/krylov.cuh"
#include "numerics/mean.cuh"
#include "numerics/multigrid.cuh"
#include "numerics/operators.cuh"
#include "numerics/periodic_poisson.cuh"
#include "numerics/poisson.cuh"
#include "numerics/relaxation.cuh"
#include "numerics/sampling.cuh"
#include "numerics/trajectory.cuh"
#include "numerics/transfer.cuh"
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdio>
#include <cuda/stream>
#include <exception>
#include <stdexcept>

namespace {
    struct Preset {
        static constexpr int3 resolution{8, 6, 4};
        static constexpr float3 origin{-2.f, 1.f, 3.f};
        static constexpr float3 spacing{.5f, .25f, 1.f};
    };

    struct RefinedPreset {
        static constexpr int3 resolution{16, 12, 8};
        static constexpr float3 origin = Preset::origin;
        static constexpr float3 spacing{.25f, .125f, .5f};
    };

    using Domain    = pyro::Grid<Preset>;
    using Pressure  = pyro::Field<Domain, pyro::FP32, pyro::Location::Cell, pyro::Storage::Aligned128, pyro::PeriodicAxes::None, pyro::Ghost<2>>;
    using Smoke     = pyro::Field<Domain, pyro::FP16, pyro::Location::Cell, pyro::Storage::Array>;
    using Pair      = pyro::Field<Domain, pyro::FP16x2, pyro::Location::Cell, pyro::Storage::Array, pyro::PeriodicAxes::None, pyro::Ghost<0, 1, 0>>;
    using FloatPair = pyro::Field<Domain, pyro::FP32x2, pyro::Location::Cell, pyro::Storage::Linear>;

    using Faces          = pyro::VectorField<Domain, pyro::FP16, pyro::VectorLayout::MAC, pyro::Storage::Aligned32>;
    using Edges          = pyro::VectorField<Domain, pyro::FP32, pyro::VectorLayout::Edge, pyro::Storage::Linear, pyro::PeriodicAxes::X>;
    using Cells          = pyro::VectorField<Domain, pyro::FP32, pyro::VectorLayout::Cell, pyro::Storage::Linear>;
    using PackedCells    = pyro::VectorField<Domain, pyro::FP16x4, pyro::VectorLayout::Cell, pyro::Storage::Array, pyro::PeriodicAxes::None, pyro::Ghost<1>>;
    using Vertices       = pyro::VectorField<Domain, pyro::FP16, pyro::VectorLayout::Vertex, pyro::Storage::Array, pyro::PeriodicAxes::XYZ>;
    using PackedVertices = pyro::VectorField<Domain, pyro::FP32x4, pyro::VectorLayout::Vertex, pyro::Storage::Linear, pyro::PeriodicAxes::XYZ, pyro::Ghost<1, 1, 1, 2, 2, 2>>;

    using PeriodicScalar = pyro::Field<Domain, pyro::FP32, pyro::Location::Vertex, pyro::Storage::Linear, pyro::PeriodicAxes::XYZ>;
    using PeriodicEdges  = pyro::VectorField<Domain, pyro::FP32, pyro::VectorLayout::Edge, pyro::Storage::Linear, pyro::PeriodicAxes::XYZ>;
    using PeriodicFaces  = pyro::VectorField<Domain, pyro::FP32, pyro::VectorLayout::MAC, pyro::Storage::Array, pyro::PeriodicAxes::XYZ>;
    using FaceVelocity   = pyro::VectorField<Domain, pyro::FP32, pyro::VectorLayout::MAC, pyro::Storage::Aligned128, pyro::PeriodicAxes::XYZ>;
    using CellVelocity   = pyro::VectorField<Domain, pyro::FP32, pyro::VectorLayout::Cell, pyro::Storage::Linear, pyro::PeriodicAxes::XYZ>;
    using PackedVelocity = pyro::VectorField<Domain, pyro::FP32x4, pyro::VectorLayout::Cell, pyro::Storage::Aligned32, pyro::PeriodicAxes::XYZ>;
    using Second         = pyro::Operators<2>;
    using Fourth         = pyro::Operators<4>;
    using Linear         = pyro::Sampler<pyro::Filter::Trilinear>;
    using Cubic          = pyro::Sampler<pyro::Filter::CatmullRom>;
    using Monotone       = pyro::Sampler<pyro::Filter::MonotoneCubic>;
    using SmokeTexture   = pyro::TextureSampler<Smoke>;
    using CellTexture    = pyro::TextureSampler<PackedCells, pyro::TextureAddress::Ghost>;
    using VertexTexture  = pyro::TextureSampler<Vertices, pyro::TextureAddress::Wrap>;

    struct Coordinates {
        __device__ float3 operator()(float3 position) const { return position; }
    };

    struct Measurements {
        pyro::FieldStatistics<double> tracer;
        cuda::std::array<pyro::FieldStatistics<double>, 3> edges;
        pyro::ErrorStatistics<double> dye_error;
        cuda::std::array<pyro::ErrorStatistics<double>, 3> vertex_error;
        pyro::EnergyStatistics<float> mac_energy;
        pyro::EnergyStatistics<double> cell_energy;
        pyro::VorticityStatistics<double> mac_vorticity, cell_vorticity;
        pyro::CourantStatistics<double> courant;
        pyro::DivergenceStatistics<double> divergence, box_divergence;
        pyro::ProjectionStatistics<double> mac_projection, cell_projection;
        pyro::ProjectionStatistics<double> box_projection;
        pyro::CellConsistency<double> consistency, box_consistency;
    };

    static_assert(Pressure::storage_box.size() == 12 * 10 * 8 && Pressure::active_box.size() == 8 * 6 * 4);
    static_assert((Pressure::Memory::prefix + Pressure::ReadView::offset({0, 0, 0})) * sizeof(float) % 128 == 0);
    static_assert(Faces::X::active_box.extent.x == 9 && Edges::Y::active_box.extent.x == 8);
    static_assert(Vertices::X::logical_box.size() == 9 * 7 * 5 && Vertices::X::active_box.size() == 8 * 6 * 4);

    static_assert(pyro::BoundaryAxis<Pressure, pyro::Axis::X>::mirror(-1, pyro::Side::Low) == 0);
    static_assert(pyro::BoundaryAxis<Faces::X, pyro::Axis::X>::mirror(-1, pyro::Side::Low) == 1);
    static_assert(pyro::FieldAxis<Vertices::X, pyro::Axis::X>::wrap(-17) == 7);

    __global__ void initialize(Pressure::WriteView pressure, Smoke::WriteView smoke, Pair::WriteView pair, Cells::WriteView cells, Vertices::WriteView vertices, Faces::WriteView faces, Edges::WriteView edges) {
        const int i = threadIdx.x;
        const int j = threadIdx.y;
        const int k = threadIdx.z;
        const float value = i + 2.f * j + 4.f * k;
        pressure.store(i, j, k, value);
        smoke.store(i, j, k, i >= 4 ? 10.f : value);
        pair.store(i, j, k, {value, -value});
        cells.store(i, j, k, {value, value + 1.f, value + 2.f});
        vertices.store(i, j, k, Domain::index_to_world<pyro::Location::Vertex>({i, j, k}));

        faces.x.store(i, j, k, static_cast<float>(i));
        faces.y.store(i, j, k, static_cast<float>(j));
        faces.z.store(i, j, k, static_cast<float>(k));
        edges.x.store(i, j, k, i + .5f);
        edges.y.store(i, j, k, j + .5f);
        edges.z.store(i, j, k, k + .5f);

        if (i || j || k) return;
        faces.x.store(8, 0, 0, 1.f);
        faces.y.store(0, 6, 0, 2.f);
        faces.z.store(0, 0, 4, 3.f);
        edges.x.store(7, 6, 4, 4.f);
        edges.y.store(7, 5, 4, 5.f);
        edges.z.store(7, 6, 3, 6.f);
    }

    struct Checks {
        int failures{};

        __device__ void expect(bool passed, const char* name) {
            if (passed) return;
            printf("FAIL %s\n", name);
            ++failures;
        }
    };

    __global__ void inspect(Pressure::ReadView pressure, Smoke::ReadView smoke, FloatPair::ReadView pair, PackedCells::ReadView cells, PackedVertices::ReadView vertices, Faces::ReadView faces, Edges::ReadView edges, cudaTextureObject_t texture, pyro::Boundary<> boundary, pyro::BoundaryValues<float> values, Pair::ReadView source, int* result) {
        Checks checks;
        constexpr float3 center{1.f, 1.f, 1.f};
        checks.expect(pressure.memory.load(pressure.offset({-1, 0, 0})) == -1.f && pressure.load(0, 1, 1) == 6.f, "ghost and linear offset");
        checks.expect(Linear::sample_clamped(pressure, {0.f, 1.f, 1.f}) == 2.5f, "ghost interpolation");
        checks.expect(Linear::sample_clamped(pressure, {-2.f, 1.f, 1.f}) == 1.f, "clamp at outer ghost");
        checks.expect(pyro::Sampler<pyro::Filter::Nearest>::sample_clamped(smoke, center) == 7.f, "nearest");
        checks.expect(Linear::sample(smoke, center) == 3.5f, "trilinear");
        checks.expect(SmokeTexture::sample(texture, center) == 3.5f, "texture trilinear");

        const auto channels = Linear::sample(pair, center);
        const auto velocity = Linear::sample(cells.packed, center);
        const auto world    = vertices.load(1, 1, 1);
        const auto index    = Domain::world_to_index<pyro::Location::Vertex>(world);
        checks.expect(channels.x == 3.5f && channels.y == -3.5f, "FP16x2 to FP32x2");
        checks.expect(velocity.x == 3.5f && velocity.y == 4.5f && velocity.z == 5.5f && velocity.w == 0.f, "cell SoA to packed");
        checks.expect(index.x == 1.f && index.y == 1.f && index.z == 1.f, "vertex packing and coordinates");
        checks.expect(faces.x.load(8, 0, 0) == 1.f && faces.y.load(0, 6, 0) == 2.f && faces.z.load(0, 0, 4) == 3.f, "MAC endpoints");
        checks.expect(edges.x.load(7, 6, 4) == 4.f && edges.y.load(7, 5, 4) == 5.f && edges.z.load(7, 6, 3) == 6.f, "periodic edge storage");
        checks.expect(boundary.load(pressure, {-1, 1, 1}, values) == pressure.load(-1, 1, 1), "on-demand Neumann");
        checks.expect(pressure.load(8, -1, -1) == 2.f, "Robin corner");
        checks.expect(faces.x.load(0, 1, 1) == 9.f, "Dirichlet endpoint");
        checks.expect(source.load(0, -1, 0).x == -2.f, "linear extrapolation");
        const auto ghost = cells.load(-1, 0, 0);
        checks.expect(ghost.x == 6.f && ghost.y == 0.f && ghost.z == 2.f, "component conditions");
        const auto wrapped = vertices.load(-1, 6, 4);
        checks.expect(wrapped.x == 1.5f && wrapped.y == 1.f && wrapped.z == 3.f, "periodic vertex corner");
        constexpr float3 wall{0.f, 2.f, 2.f};
        const float direct   = Cubic::sample(pressure, wall);
        const float extended = Cubic::sample(pressure, wall, boundary, values);
        checks.expect(direct == 8.5f && extended == direct, "cubic ghost and extension");
        checks.expect(Cubic::sample(smoke, {6.f, 2.f, 2.f}) == 10.f, "constant cubic");
        checks.expect(Monotone::sample(smoke, {5.f, 2.f, 2.f}) == 10.f, "monotone plateau");
        checks.expect(Monotone::sample_clamped(pair, {2.5f, 1.5f, 1.5f}).y == -8.f, "pair sample position");
        checks.expect(Cubic::sample(cells.packed, {2.f, 2.f, 2.f}).y == 11.5f, "packed cubic");
        checks.expect(Linear::sample(vertices, {-.5f, 0.f, 0.f}).x == -.25f, "periodic ghost seam");
        constexpr float3 point{2.25f, 2.f, 1.25f};
        const auto mac  = Linear::sample(faces, point);
        const auto edge = Linear::sample_clamped(edges, point);
        checks.expect(mac.x == point.x && mac.y == point.y && mac.z == point.z, "MAC offsets");
        checks.expect(edge.x == point.x && edge.y == point.y && edge.z == point.z, "edge offsets");
        *result = checks.failures;
    }

    __global__ void inspect_vectors(Cells::ReadView cells, PackedCells::ReadView packed, Vertices::ReadView vertices, Faces::ReadView faces, cudaTextureObject_t texture, cuda::std::array<cudaTextureObject_t, 3> textures, int* result) {
        Checks checks;
        constexpr float3 point{2.f, 2.f, 2.f};
        const auto planar = Monotone::sample(cells, point);
        const auto vector = Cubic::sample(packed, point);
        checks.expect(planar.x == 10.5f && planar.x == vector.x && planar.y == vector.y && planar.z == vector.z, "collocated vector reconstruction");
        checks.expect(CellTexture::sample(texture, {0.f, 1.f, 1.f}).x == 3.f, "texture ghost");
        constexpr float3 seam{-8.5f, 0.f, 0.f};
        const auto software = Linear::sample(vertices, seam, pyro::Boundary<float3>{}, {});
        const auto hardware = VertexTexture::sample(textures, seam);
        checks.expect(software.x == -.25f && hardware.x == software.x, "normalized texture wrap");
        const cuda::std::array<pyro::Boundary<float>, 3> boundaries{};
        const cuda::std::array<pyro::BoundaryValues<float>, 3> values{};
        checks.expect(Linear::sample(faces, {2.f, 0.f, 1.f}, boundaries, values).x == 2.f, "staggered extension");
        *result += checks.failures;
    }

    __global__ void polynomial(Pressure::WriteView dst) {
        constexpr auto box = Pressure::storage_box;
        const auto index = box.global_index({static_cast<int>(threadIdx.x), static_cast<int>(threadIdx.y), static_cast<int>(threadIdx.z)});
        const auto p = Domain::index_to_world<pyro::Location::Cell>(index);
        dst.store(index, p.x * p.x + p.y * p.y + p.z * p.z + p.x * p.y);
    }

    __global__ void inspect_operators(Pressure::ReadView scalar, Faces::ReadView faces, Cells::ReadView grad, Smoke::ReadView lap, FloatPair::ReadView pair, PeriodicScalar::ReadView dg, PeriodicScalar::ReadView fused, PeriodicFaces::ReadView curl, int* result) {
        Checks checks;
        constexpr int3 index{2, 2, 1};
        constexpr auto p = Domain::index_to_world<pyro::Location::Cell>(index);
        const auto g = grad.load(index);
        checks.expect(g.x == 2.f * p.x + p.y && g.y == 2.f * p.y + p.x && g.z == 2.f * p.z, "collocated gradient");
        checks.expect(Fourth::gradient<pyro::Axis::X>(scalar, index) == faces.x.load(index), "staggered gradient");
        checks.expect(Fourth::divergence(faces, index) == 6.f && lap.load(index) == 6.f, "quadratic Laplacian");
        checks.expect(Fourth::mixed_derivative<pyro::Axis::X, pyro::Axis::Y>(scalar, index) == 1.f, "mixed derivative");
        checks.expect(Second::second_derivative<pyro::Axis::Y>(scalar, index) == 2.f, "second derivative");
        checks.expect(Second::derivative<pyro::Axis::X>(pair, index).y == -2.f, "two-channel derivative");
        const auto rotation = Second::curl(grad, index);
        checks.expect(rotation.x == 0.f && rotation.y == 0.f && rotation.z == 0.f, "collocated curl of gradient");
        checks.expect(curl.x.load(0, 0, 0) == 0.f && curl.y.load(0, 0, 0) == 0.f && curl.z.load(0, 0, 0) == 0.f, "periodic curl of gradient");
        checks.expect(fabsf(dg.load(0, 0, 0) - fused.load(0, 0, 0)) < 1.e-5f, "periodic div grad");
        *result += checks.failures;
    }

    void check_cuda(cudaError_t error) {
        if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
    }
}

int main() try {
    const cuda::device_ref device{0};
    cuda::device_memory_pool pool{device};
    cuda::stream stream{device};
    Pressure pressure(stream, pool);
    Smoke smoke;
    Pair pair;
    FloatPair float_pair(stream, pool);
    Faces faces(stream, pool);
    Edges edges(stream, pool);
    Cells cells(stream, pool);
    PackedCells packed_cells;
    Vertices vertices;
    PackedVertices packed_vertices(stream, pool);
    auto result = cuda::make_buffer<int>(stream, pool.as_ref(), 1, cuda::no_init);

    const pyro::Texture texture{smoke.storage.array, SmokeTexture::descriptor()};
    const pyro::Texture cell_texture{packed_cells.packed.storage.array, CellTexture::descriptor()};
    const auto descriptor = VertexTexture::descriptor();
    const pyro::Texture x_texture{vertices.x.storage.array, descriptor};
    const pyro::Texture y_texture{vertices.y.storage.array, descriptor};
    const pyro::Texture z_texture{vertices.z.storage.array, descriptor};
    const cuda::std::array<cudaTextureObject_t, 3> textures{x_texture.texture, y_texture.texture, z_texture.texture};

    constexpr dim3 samples(Preset::resolution.x, Preset::resolution.y, Preset::resolution.z);
    initialize<<<1, samples, 0, stream.get()>>>(pressure.write_view(), smoke.write_view(), pair.write_view(), cells.write_view(), vertices.write_view(), faces.write_view(), edges.write_view());
    check_cuda(cudaGetLastError());
    pyro::Transfer<2>::apply(pair.read_view(), float_pair.write_view(), stream);
    pyro::Transfer<2>::apply(cells.read_view(), packed_cells.write_view(), stream);
    pyro::Transfer<2>::apply(vertices.read_view(), packed_vertices.write_view(), stream);
    check_cuda(cudaGetLastError());
    pyro::Boundary<> boundary;
    boundary.conditions[0].x_high = {pyro::Condition::Robin, 4.f, 1.f};
    const pyro::BoundaryValues<float> values{.x_low = -2.f, .x_high = 8.f};
    boundary.fill_ghost<pyro::GhostRegion::Full>(pressure.write_view(), values, stream);

    pyro::Boundary<> endpoints;
    endpoints.conditions[0].x_low = {pyro::Condition::Dirichlet};
    endpoints.apply_constraints(faces.x.write_view(), {.x_low = 9.f}, stream);

    pyro::Boundary<float2> channels;
    channels.extension.y_low = pyro::Extension::Linear;
    channels.fill_ghost(pair.write_view(), {}, stream);

    pyro::Boundary<float3> vector;
    vector.conditions[0].x_low = {pyro::Condition::Dirichlet};
    vector.fill_ghost<pyro::GhostRegion::Full>(packed_cells.write_view(), {.x_low = {3.f, -2.f, 0.f}}, stream);
    vector.fill_ghost<pyro::GhostRegion::Full>(packed_vertices.write_view(), {}, stream);
    check_cuda(cudaGetLastError());

    inspect<<<1, 1, 0, stream.get()>>>(pressure.read_view(), smoke.read_view(), float_pair.read_view(), packed_cells.read_view(), packed_vertices.read_view(), faces.read_view(), edges.read_view(), texture.texture, boundary, values, pair.read_view(), result.data());
    check_cuda(cudaGetLastError());

    inspect_vectors<<<1, 1, 0, stream.get()>>>(cells.read_view(), packed_cells.read_view(), vertices.read_view(), faces.read_view(), cell_texture.texture, textures, result.data());
    check_cuda(cudaGetLastError());

    constexpr auto n = Pressure::storage_box.extent;
    polynomial<<<1, dim3(n.x, n.y, n.z), 0, stream.get()>>>(pressure.write_view());
    Fourth::gradient(pressure.read_view(), cells.write_view(), stream);
    Fourth::gradient(pressure.read_view(), faces.write_view(), stream);
    Fourth::laplacian(pressure.read_view(), smoke.write_view(), stream);
    Second::laplacian(cells.read_view(), packed_cells.write_view(), stream, pyro::Boundary<float3>{}, pyro::BoundaryValues<float3>{});
    check_cuda(cudaGetLastError());

    PeriodicEdges gradient(stream, pool);
    PeriodicFaces curl;
    PeriodicScalar dg(stream, pool);
    PeriodicScalar fused(stream, pool);
    const cuda::std::array<pyro::Boundary<float>, 3> periodic{};
    const cuda::std::array<pyro::BoundaryValues<float>, 3> zero{};
    Fourth::gradient(vertices.x.read_view(), gradient.write_view(), stream, periodic[0], zero[0]);
    Fourth::divergence(gradient.read_view(), dg.write_view(), stream, periodic, zero);
    Fourth::curl(gradient.read_view(), curl.write_view(), stream, periodic, zero);
    Fourth::div_grad(vertices.x.read_view(), fused.write_view(), stream, periodic[0], zero[0]);
    check_cuda(cudaGetLastError());
    inspect_operators<<<1, 1, 0, stream.get()>>>(pressure.read_view(), faces.read_view(), cells.read_view(), smoke.read_view(), float_pair.read_view(), dg.read_view(), fused.read_view(), curl.read_view(), result.data());
    check_cuda(cudaGetLastError());

    pyro::Transfer<4>::apply(pressure.read_view(), faces.x.write_view(), stream);
    pyro::Transfer<2>::apply(faces.read_view(), cells.write_view(), stream);
    pyro::Transfer<4>::apply(cells.read_view(), faces.write_view(), stream, vector, pyro::BoundaryValues<float3>{});
    pyro::Transfer<2>::apply(packed_vertices.read_view(), curl.write_view(), stream);
    pyro::Transfer<2>::apply(curl.read_view(), gradient.write_view(), stream, periodic, zero);
    pyro::Transfer<4>::apply(gradient.read_view(), packed_vertices.write_view(), stream, periodic, zero);
    check_cuda(cudaGetLastError());

    using Weights = pyro::VectorField<Domain, pyro::FP32, pyro::VectorLayout::MAC, pyro::Storage::Aligned128>;
    Weights weights(stream, pool);
    pyro::Transfer<2>::apply(pressure.read_view(), weights.x.write_view(), stream);
    pyro::Transfer<2>::apply(pressure.read_view(), weights.y.write_view(), stream);
    pyro::Transfer<2>::apply(pressure.read_view(), weights.z.write_view(), stream);
    using BoxProjection = pyro::Projection<Domain, pyro::PeriodicAxes::None>;
    constexpr pyro::FlowConditions box_conditions{.x_high = {pyro::FlowCondition::PressureRobin, 4.f, 1.f},
                                                  .y_low = {pyro::FlowCondition::SlipWall},
                                                  .y_high = {pyro::FlowCondition::PressureDirichlet},
                                                  .z_high = {pyro::FlowCondition::PressureNeumann}};
    const BoxProjection box_projection(box_conditions);
    const auto& conditions = box_projection.boundary.pressure;
    const pyro::PoissonOperator<Domain, pyro::PeriodicAxes::None, pyro::PoissonStencil::Second, Weights::ReadView> weighted(conditions, weights.read_view());
    Pressure box_rhs(stream, pool);
    Pressure box_result(stream, pool);
    weighted.build_rhs(pressure.read_view(), box_rhs.write_view(), values, stream);
    weighted.diagonal(box_result.write_view(), stream);
    weighted.apply(pressure.read_view(), box_result.write_view(), stream);
    weighted.residual(pressure.read_view(), box_rhs.read_view(), box_result.write_view(), stream);

    const pyro::Relaxation<pyro::RelaxationMethod::Jacobi> jacobi;
    const pyro::Relaxation<pyro::RelaxationMethod::WeightedJacobi> smoother{2.f / 3.f};
    const pyro::Relaxation<pyro::RelaxationMethod::RedBlackGaussSeidel> gs;
    const pyro::Relaxation<pyro::RelaxationMethod::RedBlackSOR> sor{1.5f};
    Pressure box_solution[2]{{stream, pool}, {stream, pool}};
    Pressure box_inverse(stream, pool);
    weighted.inverse_diagonal(box_inverse.write_view(), stream);
    pyro::Transfer<2>::apply(pressure.read_view(), box_solution[0].write_view(), stream);
    int box_slot = jacobi.run(weighted, box_rhs.read_view(), box_solution, 0, 1, stream);
    box_slot = smoother.run(weighted, box_rhs.read_view(), box_solution, box_slot, 2, stream, box_inverse.read_view());
    gs.run(weighted, box_rhs.read_view(), box_solution[box_slot], 1, stream);
    sor.run<pyro::SweepOrder::BlackRed, pyro::ColorMapping::FullGrid>(weighted, box_rhs.read_view(), box_solution[box_slot], 2, stream, box_inverse.read_view());
    weighted.residual(box_solution[box_slot].read_view(), box_rhs.read_view(), box_result.write_view(), stream);

    using BoxKrylov = pyro::Krylov<Domain, pyro::PeriodicAxes::None>;
    using PeriodicKrylov = pyro::Krylov<Domain, pyro::PeriodicAxes::XYZ, float, 128>;
    using BoxMG = pyro::Multigrid<Domain, pyro::PeriodicAxes::None, 2, pyro::IntergridMethod::Trilinear, pyro::RelaxationMethod::RedBlackSOR, float, double, pyro::ColorMapping::FullGrid>;
    using NeumannMG = pyro::Multigrid<Domain, pyro::PeriodicAxes::None, 2, pyro::IntergridMethod::PiecewiseConstant, pyro::RelaxationMethod::RedBlackGaussSeidel>;
    using PeriodicMG = pyro::Multigrid<pyro::Grid<RefinedPreset>, pyro::PeriodicAxes::XYZ, 3, pyro::IntergridMethod::Trilinear, pyro::RelaxationMethod::WeightedJacobi, void, float>;
    using FineKrylov = pyro::Krylov<PeriodicMG::Domain, pyro::PeriodicAxes::XYZ>;
    using BoxWork = BoxKrylov::MultigridWorkspace<BoxMG>;
    using NeumannWork = BoxKrylov::MultigridWorkspace<NeumannMG>;
    using FineWork = FineKrylov::MultigridWorkspace<PeriodicMG>;
    constexpr auto solver_bytes = std::max({BoxWork::byte_count, NeumannWork::byte_count, FineWork::byte_count, PeriodicKrylov::Workspace::byte_count});
    auto solver_storage = cuda::make_buffer<std::byte>(stream, pool.as_ref(), solver_bytes, cuda::no_init);
    const BoxKrylov::Workspace box_work(solver_storage.data());
    auto box_report = cuda::make_buffer<BoxKrylov::Report>(stream, pool.as_ref(), 1, cuda::no_init);
    BoxKrylov::solve_fixed<pyro::KrylovMethod::CG, pyro::InitialGuess::Zero>(
        weighted, box_rhs.read_view(), box_solution[box_slot], box_work, {8}, box_report.data(), stream);
    [[maybe_unused]] const auto pcg_report = BoxKrylov::solve_until<pyro::KrylovMethod::CachedDiagonalPCG, pyro::InitialGuess::Existing>(
        weighted, box_rhs.read_view(), box_solution[box_slot], box_work, {1.e-6, 1.e-5, 40, 5, 12}, stream, box_inverse.read_view());

    const BoxMG box_mg(conditions, 2.f, {.omega = 1.2f});
    box_mg.op.build_rhs(pressure.read_view(), box_rhs.write_view(), values, stream);
    [[maybe_unused]] const auto mg_report = box_mg.solve_until<pyro::InitialGuess::Existing>(
        box_rhs.read_view(), box_solution[box_slot], BoxMG::Workspace{solver_storage.data()}, {1.e-6, 1.e-5, 8, 2}, stream);
    [[maybe_unused]] const auto mgpcg_report = BoxKrylov::solve_until<pyro::KrylovMethod::MGPCG, pyro::InitialGuess::Existing>(
        box_mg, box_rhs.read_view(), box_solution[box_slot], BoxWork{solver_storage.data()}, {1.e-6, 1.e-5, 12, 3, 5}, stream);
    const NeumannMG neumann_mg;
    neumann_mg.apply_preconditioner(box_rhs.read_view(), box_result.write_view(), NeumannMG::Workspace{solver_storage.data()}, stream);
    neumann_mg.op.apply(pressure.read_view(), box_rhs.write_view(), stream);
    BoxKrylov::solve_fixed<pyro::KrylovMethod::MGPCG, pyro::InitialGuess::Zero, pyro::MultigridProjection::Separate>(
        neumann_mg, box_rhs.read_view(), box_result, NeumannWork{solver_storage.data()}, {4, 2}, box_report.data(), stream);

    Weights box_faces(stream, pool);
    const auto cg = BoxProjection::bind_krylov<pyro::KrylovMethod::CG, pyro::InitialGuess::Zero>(
        weighted, box_work, pyro::FixedBudget{8}, stream, box_report.data());
    const auto cached = BoxProjection::bind_krylov<pyro::KrylovMethod::CachedDiagonalPCG, pyro::InitialGuess::Existing>(
        weighted, box_work, pyro::FixedBudget{4}, stream, box_report.data(), box_inverse.read_view());
    const BoxMG::Workspace box_mg_work(solver_storage.data());
    const auto mg = BoxProjection::bind_multigrid<pyro::InitialGuess::Zero>(
        box_mg, box_mg_work, BoxMG::FixedBudget{3}, stream, box_mg_work.report);
    const auto mgpcg = BoxProjection::bind_krylov<pyro::KrylovMethod::MGPCG, pyro::InitialGuess::Existing>(
        box_mg, BoxWork{solver_storage.data()}, pyro::Tolerance<double>{1.e-6, 1.e-5, 8, 2}, stream);
    const pyro::BoundaryValues<float> box_values{.x_low = -2.f, .x_high = 8.f, .z_high = .5f};
    box_projection.reconstruct_faces(cells.read_view(), box_faces.write_view(), box_values, stream);
    box_projection.project_faces(box_faces.write_view(), box_rhs, box_result, cg, box_values);
    box_projection.project_cells<2, pyro::FacePrediction::Provided>(cells.write_view(), box_faces.write_view(), box_rhs, box_result, cached, box_values);
    box_projection.project_cells(cells.write_view(), box_faces.write_view(), box_rhs, box_result, mg, box_values);
    [[maybe_unused]] const auto projected = box_projection.project_faces(box_faces.write_view(), box_rhs, box_result, mgpcg, box_values);

    using Mixed = pyro::Field<Domain, pyro::FP32, pyro::Location::Cell, pyro::Storage::Linear, pyro::PeriodicAxes::YZ>;
    Mixed mixed_rhs(stream, pool);
    Mixed mixed_result(stream, pool);
    const pyro::PoissonOperator<Domain, pyro::PeriodicAxes::YZ> mixed(conditions);
    mixed.diagonal(mixed_rhs.write_view(), stream);
    mixed.build_rhs(mixed_rhs.write_view(), values, stream);
    mixed.apply(mixed_rhs.read_view(), mixed_result.write_view(), stream);
    sor.run(mixed, mixed_rhs.read_view(), mixed_result, 1, stream);
    gs.run<pyro::SweepOrder::BlackRed>(mixed, mixed_rhs.read_view(), mixed_result, 1, stream);

    using MixedProjection = pyro::Projection<Domain, pyro::PeriodicAxes::YZ>;
    const MixedProjection mixed_projection(box_conditions);
    pyro::VectorField<Domain, pyro::FP32, pyro::VectorLayout::MAC, pyro::Storage::Linear, pyro::PeriodicAxes::YZ> mixed_faces(stream, pool);
    pyro::VectorField<Domain, pyro::FP32x4, pyro::VectorLayout::Cell, pyro::Storage::Aligned32, pyro::PeriodicAxes::YZ> mixed_cells(stream, pool);
    check_cuda(cudaMemsetAsync(mixed_cells.packed.storage.buffer.data(), 0, mixed_cells.packed.storage.buffer.size() * sizeof(float4), stream.get()));
    const auto mixed_solve = MixedProjection::bind_krylov<pyro::KrylovMethod::DiagonalPCG, pyro::InitialGuess::Zero>(
        mixed, pyro::Krylov<Domain, pyro::PeriodicAxes::YZ>::Workspace{solver_storage.data()}, pyro::FixedBudget{6}, stream, box_report.data());
    mixed_projection.project_cells(mixed_cells.write_view(), mixed_faces.write_view(), mixed_rhs, mixed_result, mixed_solve, box_values);

    pyro::PeriodicProjection<Domain> projection(stream, pool);
    projection.poisson.solve<pyro::PoissonStencil::Second>(dg.read_view(), fused.write_view());
    projection.poisson.solve<pyro::PoissonStencil::Laplacian4>(dg.read_view(), fused.write_view());
    projection.poisson.solve<pyro::PoissonStencil::DivGrad4>(dg.write_view());
    check_cuda(cudaGetLastError());

    FaceVelocity face_velocity(stream, pool);
    CellVelocity cell_velocity(stream, pool);
    PackedVelocity packed_velocity(stream, pool);
    using Scalar = pyro::PeriodicProjection<Domain>::Potential;
    Scalar expansion(stream, pool);
    pyro::Transfer<2>::apply(curl.read_view(), face_velocity.write_view(), stream);
    pyro::Transfer<2>::apply(face_velocity.read_view(), cell_velocity.write_view(), stream, periodic, zero);
    pyro::Transfer<2>::apply(cell_velocity.read_view(), packed_velocity.write_view(), stream);
    Second::divergence(face_velocity.read_view(), expansion.write_view(), stream, periodic, zero);
    const pyro::PoissonOperator<Domain, pyro::PeriodicAxes::XYZ> second;
    const pyro::PoissonOperator<Domain, pyro::PeriodicAxes::XYZ, pyro::PoissonStencil::DivGrad4> div_grad;
    const pyro::PoissonOperator<Domain, pyro::PeriodicAxes::XYZ, pyro::PoissonStencil::Laplacian4, float> laplacian({}, 2.f);
    Scalar periodic_solution[2]{{stream, pool}, {stream, pool}};
    second.apply(expansion.read_view(), periodic_solution[0].write_view(), stream);
    div_grad.diagonal(projection.phi.write_view(), stream);
    div_grad.apply(expansion.read_view(), projection.phi.write_view(), stream);
    laplacian.diagonal(projection.phi.write_view(), stream);
    laplacian.apply(expansion.read_view(), projection.phi.write_view(), stream);
    pyro::CellMean<Domain> mean(stream, pool);
    pyro::CellMean<Domain, float, 128> mean_fp32(stream, pool);
    auto averages = cuda::make_buffer<double>(stream, pool.as_ref(), 2, cuda::no_init);
    auto average_fp32 = cuda::make_buffer<float>(stream, pool.as_ref(), 1, cuda::no_init);
    mean.compute(expansion.read_view(), averages.data());
    int periodic_slot = smoother.run(div_grad, expansion.read_view(), periodic_solution, 0, 3, stream);
    mean.remove(periodic_solution[periodic_slot], averages.data() + 1);
    periodic_slot = smoother.run(laplacian, expansion.read_view(), periodic_solution, periodic_slot, 2, stream);
    mean_fp32.remove(periodic_solution[periodic_slot], average_fp32.data());
    const PeriodicKrylov::Workspace periodic_work(solver_storage.data());
    auto periodic_report = cuda::make_buffer<PeriodicKrylov::Report>(stream, pool.as_ref(), 1, cuda::no_init);
    PeriodicKrylov::solve_fixed<pyro::KrylovMethod::DiagonalPCG, pyro::InitialGuess::Existing>(
        div_grad, expansion.read_view(), periodic_solution[periodic_slot], periodic_work, {12, 8}, periodic_report.data(), stream);
    const PeriodicMG periodic_mg({}, {.sweeps = 3, .coarse_steps = 15});
    const PeriodicMG::Workspace mg_work(solver_storage.data());
    PeriodicMG::Cell<0> fine_rhs(stream, pool);
    PeriodicMG::Cell<0> fine_solution(stream, pool);
    const pyro::Intergrid<PeriodicMG::Domain, Domain, pyro::PeriodicAxes::XYZ> refinement;
    refinement.prolong(expansion.read_view(), fine_rhs.write_view(), stream);
    periodic_mg.solve_fixed<pyro::InitialGuess::Zero>(fine_rhs.read_view(), fine_solution, mg_work, {3}, mg_work.report, stream);
    const FineWork fine_work(solver_storage.data());
    FineKrylov::solve_fixed<pyro::KrylovMethod::MGPCG, pyro::InitialGuess::Zero>(
        periodic_mg, fine_rhs.read_view(), fine_solution, fine_work, {4, 2}, box_report.data(), stream);
    FineKrylov::solve_fixed<pyro::KrylovMethod::MGPCG, pyro::InitialGuess::Zero, pyro::MultigridProjection::Separate>(
        periodic_mg, fine_rhs.read_view(), fine_solution, fine_work, {4, 2}, box_report.data(), stream);
    projection.project_faces<2>(face_velocity.write_view());
    projection.project_faces<4>(face_velocity.write_view(), expansion.read_view());
    projection.project_cells<2, 2>(cell_velocity.write_view(), face_velocity.write_view());
    projection.project_cells<2, 4>(packed_velocity.write_view(), face_velocity.write_view(), expansion.read_view());
    projection.project_cells<4, 2>(packed_velocity.write_view(), face_velocity.write_view());
    projection.project_cells<4, 4>(cell_velocity.write_view(), face_velocity.write_view(), expansion.read_view());
    using Periodic = pyro::Projection<Domain, pyro::PeriodicAxes::XYZ>;
    const pyro::PoissonOperator<Domain, pyro::PeriodicAxes::XYZ, pyro::PoissonStencil::DivGrad4, float> scaled({}, 2.f);
    const auto fft_solve = Periodic::bind_fft(scaled, projection.poisson);
    Periodic{}.project_cells<4>(packed_velocity.write_view(), face_velocity.write_view(), periodic_solution[0], projection.phi, fft_solve, {}, expansion.read_view());
    check_cuda(cudaGetLastError());

    using FaceMap = pyro::Field<Domain, pyro::FP32x4, pyro::Location::FaceX, pyro::Storage::Linear, pyro::PeriodicAxes::XYZ>;
    using Euler = pyro::Trajectory<Domain, pyro::TraceMethod::Euler>;
    using Midpoint = pyro::Trajectory<Domain, pyro::TraceMethod::Midpoint>;
    using Heun = pyro::Trajectory<Domain, pyro::TraceMethod::Heun>;
    using Kutta3 = pyro::Trajectory<Domain, pyro::TraceMethod::Kutta3>;
    using RK4 = pyro::Trajectory<Domain, pyro::TraceMethod::RK4, 2>;
    constexpr float dt = .01f;
    CellVelocity positions(stream, pool);
    FaceMap face_map(stream, pool);
    const cuda::std::array components{positions.x.write_view(), positions.y.write_view(), positions.z.write_view()};
    Euler::map<pyro::TraceDirection::Forward, pyro::Filter::MonotoneCubic>(packed_velocity.read_view(), components, dt, stream);
    Midpoint::map<pyro::TraceDirection::Backward, pyro::Filter::Trilinear>(face_velocity.read_view(), face_map.write_view(), dt, stream);
    Heun::map<pyro::TraceDirection::Backward, pyro::Filter::CatmullRom>(cell_velocity.read_view(), positions.write_view(), dt, stream);
    Kutta3::map<pyro::TraceDirection::Forward, pyro::Filter::Nearest>(gradient.read_view(), positions.write_view(), dt, stream);
    RK4::map<pyro::TraceDirection::Backward, pyro::Filter::Trilinear>(curl.read_view(), face_velocity.read_view(), positions.write_view(), dt, stream);
    RK4::map<pyro::TraceDirection::Forward, pyro::Filter::Trilinear>(pyro::TextureVelocity<Vertices>{textures}, face_map.write_view(), dt, stream);
    check_cuda(cudaGetLastError());

    using SL = pyro::Advection<pyro::AdvectionMethod::SemiLagrangian, pyro::Filter::Trilinear>;
    using Mac = pyro::Advection<pyro::AdvectionMethod::MacCormack, pyro::Filter::Trilinear, pyro::Limiter::Clamp>;
    using Mac4 = pyro::Advection<pyro::AdvectionMethod::MacCormack, pyro::Filter::Trilinear, pyro::Limiter::Revert, 4>;
    using BFECC = pyro::Advection<pyro::AdvectionMethod::BFECC, pyro::Filter::CatmullRom, pyro::Limiter::Revert>;
    using EdgeAdvection = pyro::Advection<pyro::AdvectionMethod::BFECC, pyro::Filter::Trilinear, pyro::Limiter::Revert>;
    FaceVelocity next_faces(stream, pool);
    Scalar next_scalar(stream, pool);
    using FaceWork = Mac::Workspace<FaceVelocity, FaceVelocity>;
    using CellWork = Mac::Workspace<FaceVelocity, PackedVelocity>;
    using TransferWork = Mac4::Workspace<Scalar, FaceVelocity::X>;
    using ScalarWork = BFECC::Workspace<Scalar, Scalar, true>;
    using EdgeWork = EdgeAdvection::Workspace<PackedVelocity, PeriodicEdges, true>;
    constexpr auto bytes = std::max({FaceWork::byte_count, CellWork::byte_count, TransferWork::byte_count, ScalarWork::byte_count, EdgeWork::byte_count});
    auto scratch = cuda::make_buffer<std::byte>(stream, pool.as_ref(), bytes, cuda::no_init);
    FaceWork face_work(scratch.data());
    CellWork cell_work(scratch.data());
    TransferWork transfer_work(scratch.data());
    ScalarWork scalar_work(scratch.data());
    EdgeWork edge_work(scratch.data());
    SL::apply<Midpoint, pyro::Filter::Trilinear>(face_velocity.read_view(), next_faces.write_view(), face_velocity.read_view(), dt, stream);
    Mac::apply<Midpoint, pyro::Filter::Trilinear>(face_velocity.read_view(), next_faces.write_view(), face_velocity.read_view(), face_work, dt, stream);
    Mac::apply<Euler, pyro::Filter::Trilinear>(face_velocity.read_view(), packed_velocity.write_view(), face_velocity.read_view(), cell_work, dt, stream);
    EdgeAdvection::apply<Euler, pyro::Filter::Trilinear>(packed_velocity.read_view(), gradient.write_view(), pyro::TextureVelocity<Vertices>{textures}, edge_work, dt, stream);
    BFECC::apply<Midpoint, pyro::Filter::Trilinear>(expansion.read_view(), next_scalar.write_view(), face_velocity.read_view(), next_faces.read_view(), scalar_work, dt, stream);
    SL::apply_mapped(pyro::TextureSource<Vertices>{vertices.read_view(), textures}, cell_velocity.write_view(), positions.read_view(), stream);
    Midpoint::map<pyro::TraceDirection::Backward, pyro::Filter::Trilinear>(face_velocity.read_view(), face_map.write_view(), dt, stream);
    Midpoint::map<pyro::TraceDirection::Forward, pyro::Filter::Trilinear>(face_velocity.read_view(), positions.write_view(), dt, stream);
    const cuda::std::array forward{positions.x.read_view(), positions.y.read_view(), positions.z.read_view()};
    Mac4::apply_mapped(expansion.read_view(), next_faces.x.write_view(), face_map.read_view(), forward, transfer_work, stream);
    pyro::Field<Domain, pyro::FP32x4, pyro::Location::FaceY, pyro::Storage::Linear, pyro::PeriodicAxes::XYZ> face_map_y(stream, pool);
    pyro::Field<Domain, pyro::FP32x4, pyro::Location::FaceZ, pyro::Storage::Linear, pyro::PeriodicAxes::XYZ> face_map_z(stream, pool);
    Midpoint::map<pyro::TraceDirection::Backward, pyro::Filter::Trilinear>(face_velocity.read_view(), face_map_y.write_view(), dt, stream);
    Midpoint::map<pyro::TraceDirection::Backward, pyro::Filter::Trilinear>(face_velocity.read_view(), face_map_z.write_view(), dt, stream);
    const cuda::std::tuple face_maps{face_map.read_view(), face_map_y.read_view(), face_map_z.read_view()};
    SL::apply_mapped(packed_velocity.read_view(), next_faces.write_view(), face_maps, stream);
    constexpr pyro::AdvectionBoundary<pyro::PeriodicAxes::None, true> velocity_boundary(box_conditions);
    constexpr pyro::AdvectionBoundary<pyro::PeriodicAxes::YZ> scalar_boundary(box_conditions);
    const pyro::BoundaryValues<float3> inlet_velocity{.x_low = {2.f, 0.f, 0.f}};
    const pyro::AdvectionValues<float> inlet{{.x_low = 1.f}, {.x_low = 2.f}};
    using CellMap = pyro::Field<Domain, pyro::FP32x4, pyro::Location::Cell, pyro::Storage::Linear, pyro::PeriodicAxes::YZ>;
    using MixedFaceMap = pyro::Field<Domain, pyro::FP32x4, pyro::Location::FaceX, pyro::Storage::Linear, pyro::PeriodicAxes::YZ>;
    using BoxMacWork = Mac::Workspace<Weights, Faces>;
    using BoxCellWork = BFECC::Workspace<Weights, Cells, true>;
    using MixedWork = BFECC::Workspace<Mixed, Mixed, true>;
    using MixedFaceWork = Mac4::Workspace<Mixed, decltype(mixed_faces.x)>;
    constexpr auto box_bytes = std::max({BoxMacWork::byte_count, BoxCellWork::byte_count, MixedWork::byte_count, MixedFaceWork::byte_count});
    auto box_scratch = cuda::make_buffer<std::byte>(stream, pool.as_ref(), box_bytes, cuda::no_init);
    BoxMacWork mac_work(box_scratch.data());
    BoxCellWork cells_work(box_scratch.data());
    MixedWork mixed_work(box_scratch.data());
    MixedFaceWork mixed_face_work(box_scratch.data());
    Mac::apply<Midpoint, pyro::Filter::Trilinear>(box_faces.read_view(), faces.write_view(), box_faces.read_view(), velocity_boundary, inlet_velocity, mac_work, dt, stream);
    BFECC::apply<Euler, pyro::Filter::Nearest>(box_faces.read_view(), cells.write_view(), box_faces.read_view(), velocity_boundary, inlet_velocity, cells_work, dt, stream);
    velocity_boundary.extension<float3>().fill_ghost<pyro::GhostRegion::Full>(packed_cells.write_view(), pyro::BoundaryValues<float3>{}, stream);
    SL::apply<Heun, pyro::Filter::MonotoneCubic>(pyro::TextureSource<PackedCells>{packed_cells.read_view(), cell_texture.texture},
                                                 faces.write_view(), box_faces.read_view(), velocity_boundary, inlet_velocity, dt, stream);
    CellMap backward_map(stream, pool), forward_map(stream, pool);
    MixedFaceMap mixed_face_map(stream, pool);
    const auto carrier = mixed_faces.read_view();
    RK4::map<pyro::TraceDirection::Backward, pyro::Filter::Trilinear>(carrier, carrier, backward_map.write_view(), scalar_boundary, dt, stream);
    RK4::map<pyro::TraceDirection::Forward, pyro::Filter::Trilinear>(carrier, carrier, forward_map.write_view(), scalar_boundary, dt, stream);
    BFECC::apply_mapped(mixed_rhs.read_view(), mixed_result.write_view(), backward_map.read_view(), forward_map.read_view(), scalar_boundary, inlet, mixed_work, stream);
    Kutta3::map<pyro::TraceDirection::Backward, pyro::Filter::CatmullRom>(carrier, mixed_face_map.write_view(), scalar_boundary, dt, stream);
    Kutta3::map<pyro::TraceDirection::Forward, pyro::Filter::CatmullRom>(carrier, forward_map.write_view(), scalar_boundary, dt, stream);
    Mac4::apply_mapped(mixed_result.read_view(), mixed_faces.x.write_view(), mixed_face_map.read_view(), forward_map.read_view(), scalar_boundary, inlet, mixed_face_work, stream);
    check_cuda(cudaGetLastError());

    using MacState = pyro::MacState<FaceVelocity>;
    MacState mac_state(stream, pool);
    pyro::Transfer<2>::apply(face_velocity.read_view(), mac_state.face[0].write_view(), stream);
    pyro::Step<MacState> mac_step(mac_state, stream, pool);
    mac_step.bind_velocity<Mac, Midpoint, pyro::Filter::Trilinear>();
    mac_step.bind_fft();
    mac_step.prepare();
    mac_step.project_initial();
    mac_step.advance_async(dt);
    pyro::Diagnostics<Domain> diagnostics(stream, pool);
    pyro::Diagnostics<Domain, float, 128> single_precision(stream, pool);
    pyro::DiagnosticBatch<Measurements> history(1, stream, pool);
    auto output = history.device.data();
    box_projection.project_cells(cells.write_view(), box_faces.write_view(), box_rhs, box_result, cg, box_values, pressure.read_view());
    diagnostics.divergence<2>(box_faces.read_view(), &output->box_divergence, pressure.read_view());
    diagnostics.projection(weighted, box_faces.read_view(), box_rhs.read_view(), box_result.read_view(), &output->box_projection, pressure.read_view());
    diagnostics.cell_consistency(box_projection, weighted, cells.read_view(), box_faces.read_view(), box_values, &output->box_consistency, pressure.read_view());
    Scalar rhs(stream, pool);
    mac_step.advance_async_with_rhs(dt, {}, rhs);
    const auto mac_faces = mac_state.face[mac_state.current].read_view();
    diagnostics.projection(mac_step, rhs.read_view(), &output->mac_projection);
    diagnostics.divergence<2>(mac_faces, &output->divergence);
    diagnostics.courant(mac_faces, dt, &output->courant);
    diagnostics.vorticity<2>(mac_faces, &output->mac_vorticity);
    single_precision.energy(mac_faces, &output->mac_energy);
    check_cuda(cudaGetLastError());

    using CellState = pyro::CellState<PackedVelocity, FaceVelocity>;
    using Dye = pyro::Field<Domain, pyro::FP16, pyro::Location::Cell, pyro::Storage::Array, pyro::PeriodicAxes::XYZ>;
    CellState cell_state(stream, pool);
    Dye dye[2];
    Scalar tracer[2]{{stream, pool}, {stream, pool}};
    PeriodicScalar marker[2]{{stream, pool}, {stream, pool}};
    PeriodicEdges edge_marker[2]{{stream, pool}, {stream, pool}};
    const auto dye_desc = pyro::TextureSampler<Dye, pyro::TextureAddress::Wrap>::descriptor();
    const pyro::Texture dye_a{dye[0].storage.array, dye_desc};
    const pyro::Texture dye_b{dye[1].storage.array, dye_desc};
    pyro::Transfer<2>::apply(packed_velocity.read_view(), cell_state.cell[0].write_view(), stream);
    pyro::Transfer<2>::apply(expansion.read_view(), dye[0].write_view(), stream);
    pyro::Transfer<2>::apply(expansion.read_view(), tracer[0].write_view(), stream);
    pyro::Transfer<2>::apply(vertices.x.read_view(), marker[0].write_view(), stream);
    pyro::Transfer<2>::apply(gradient.read_view(), edge_marker[0].write_view(), stream);
    pyro::Step<CellState, decltype(div_grad), 4> cell_step(cell_state, stream, pool);
    cell_step.bind_velocity<SL, Midpoint, pyro::Filter::Trilinear>();
    cell_step.bind_fft(div_grad);
    cell_step.add_field<Mac, Midpoint, pyro::Filter::Trilinear, pyro::CarrierTime::Old>(marker);
    const auto group = cell_step.add_map_group<pyro::Location::Cell, Midpoint, pyro::Filter::Trilinear, pyro::CarrierTime::Interpolated>();
    cell_step.add_mapped<SL>(group, dye, std::array{dye_a.texture, dye_b.texture});
    cell_step.add_mapped<BFECC, true>(group, tracer);
    cell_step.add_mapped<SL>(cell_step.add_map_group<pyro::Location::EdgeX, Midpoint, pyro::Filter::Trilinear>(), edge_marker);
    cell_step.add_mapped<SL>(cell_step.add_map_group<pyro::Location::EdgeY, Midpoint, pyro::Filter::Trilinear>(), edge_marker);
    cell_step.add_mapped<SL>(cell_step.add_map_group<pyro::Location::EdgeZ, Midpoint, pyro::Filter::Trilinear>(), edge_marker);
    cell_step.prepare();
    cell_step.project_initial({}, expansion.read_view());
    cell_step.advance_async(dt, {}, expansion.read_view());
    cell_step.advance_checked_with_rhs(dt, {}, rhs, expansion.read_view());
    const int current = cell_state.current;
    diagnostics.projection(cell_step, rhs.read_view(), &output->cell_projection);
    diagnostics.cell_consistency(cell_step, &output->consistency);
    diagnostics.energy(cell_state.cell[current].read_view(), &output->cell_energy);
    diagnostics.vorticity<4>(cell_state.cell[current].read_view(), &output->cell_vorticity);
    diagnostics.statistics(tracer[current].read_view(), &output->tracer);
    diagnostics.statistics(edge_marker[current].read_view(), &output->edges);
    diagnostics.error(dye[current].read_view(), tracer[current].read_view(), &output->dye_error);
    diagnostics.error(vertices.read_view(), Coordinates{}, &output->vertex_error);

    using BoxState = pyro::CellState<Cells, Weights>;
    using BoxDye = pyro::Field<Domain, pyro::FP16, pyro::Location::Cell, pyro::Storage::Array, pyro::PeriodicAxes::None, pyro::Ghost<1>>;
    using BoxStep = pyro::Step<BoxState, decltype(box_mg.op)>;
    BoxState box_state(stream, pool);
    BoxStep::Potential retained(stream, pool);
    BoxDye box_dye[2];
    Pressure box_marker[2]{{stream, pool}, {stream, pool}};
    const auto ghost_desc = pyro::TextureSampler<BoxDye, pyro::TextureAddress::Ghost>::descriptor();
    const pyro::Texture ghost_a{box_dye[0].storage.array, ghost_desc};
    const pyro::Texture ghost_b{box_dye[1].storage.array, ghost_desc};
    pyro::Transfer<2>::apply(cells.read_view(), box_state.cell[0].write_view(), stream);
    pyro::Transfer<2>::apply(pressure.read_view(), box_dye[0].write_view(), stream);
    pyro::Transfer<2>::apply(pressure.read_view(), box_marker[0].write_view(), stream);
    BoxStep box_step(box_state, box_conditions, stream, pool);
    box_step.bind_velocity<SL, Midpoint, pyro::Filter::Trilinear>(inlet_velocity);
    box_step.bind_face_prediction<Mac, Midpoint, pyro::Filter::Trilinear>(inlet_velocity);
    box_step.bind_krylov<pyro::KrylovMethod::MGPCG, pyro::InitialGuess::Existing>(box_mg, pyro::FixedBudget{3});
    const auto box_group = box_step.add_map_group<pyro::Location::Cell, Midpoint, pyro::Filter::Trilinear, pyro::CarrierTime::Interpolated>();
    box_step.add_mapped<SL>(box_group, box_dye, inlet, std::array{ghost_a.texture, ghost_b.texture});
    box_step.add_mapped<BFECC, true>(box_group, box_marker, inlet);
    box_step.prepare();
    box_step.project_initial(box_values);
    box_step.advance_async_with_rhs(dt, box_values, retained);
    box_step.check();
    diagnostics.projection(box_step, retained.read_view(), &output->box_projection);
    diagnostics.cell_consistency(box_step, &output->box_consistency);

    using BoxMac = pyro::MacState<Weights>;
    BoxMac box_mac(stream, pool);
    pyro::Transfer<2>::apply(box_faces.read_view(), box_mac.face[0].write_view(), stream);
    pyro::Step<BoxMac, decltype(weighted), 2, pyro::StepControl::Tolerance, Pressure> weighted_step(box_mac, box_conditions, stream, pool);
    weighted_step.bind_velocity<SL, Euler, pyro::Filter::Trilinear>(inlet_velocity);
    weighted_step.bind_krylov<pyro::KrylovMethod::CachedDiagonalPCG>(weighted, pyro::Tolerance<double>{1.e-6, 1.e-5, 12, 4}, box_inverse.read_view());
    weighted_step.add_field<Mac, Midpoint, pyro::Filter::Trilinear>(box_marker, inlet);
    weighted_step.prepare();
    weighted_step.project_initial(box_values, pressure.read_view());
    weighted_step.advance_checked(dt, box_values, pressure.read_view());

    pyro::Step<BoxMac, decltype(box_mg.op)> mg_step(box_mac, box_conditions, stream, pool);
    mg_step.bind_velocity<SL, Euler, pyro::Filter::Trilinear>(inlet_velocity);
    mg_step.bind_multigrid(box_mg, BoxMG::FixedBudget{2});
    mg_step.prepare();
    mg_step.advance_checked(dt, box_values);
    cuda::pinned_memory_pool pinned;
    auto host = cuda::make_buffer<Measurements>(stream, pinned.as_ref(), history.device.size(), cuda::no_init);
    check_cuda(history.copy_async(host.data(), stream));
    check_cuda(cudaGetLastError());

    int failures;
    check_cuda(cudaMemcpyAsync(&failures, result.data(), sizeof(failures), cudaMemcpyDeviceToHost, stream.get()));
    stream.sync();
    std::printf("CUDA smoke checks: %d failed\n", failures);
    return failures != 0;
} catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
}
