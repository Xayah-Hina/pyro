#include "grid/boundary.cuh"
#include "grid/vector_field.cuh"
#include "numerics/operators.cuh"
#include "numerics/sampling.cuh"
#include "numerics/transfer.cuh"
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
    using Second         = pyro::Operators<2>;
    using Fourth         = pyro::Operators<4>;
    using Linear         = pyro::Sampler<pyro::Filter::Trilinear>;
    using Cubic          = pyro::Sampler<pyro::Filter::CatmullRom>;
    using Monotone       = pyro::Sampler<pyro::Filter::MonotoneCubic>;
    using SmokeTexture   = pyro::TextureSampler<Smoke>;
    using CellTexture    = pyro::TextureSampler<PackedCells, pyro::TextureAddress::Ghost>;
    using VertexTexture  = pyro::TextureSampler<Vertices, pyro::TextureAddress::Wrap>;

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

    int failures;
    check_cuda(cudaMemcpyAsync(&failures, result.data(), sizeof(failures), cudaMemcpyDeviceToHost, stream.get()));
    stream.sync();
    std::printf("CUDA smoke checks: %d failed\n", failures);
    return failures != 0;
} catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
}
