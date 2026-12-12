#include "grid/sampling.cuh"
#include "grid/vector_field.cuh"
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
    using Pressure  = pyro::Field<Domain, pyro::FP32, pyro::Location::Cell, pyro::Storage::Aligned128, pyro::PeriodicAxes::None, pyro::Ghost<1>>;
    using Smoke     = pyro::Field<Domain, pyro::FP16, pyro::Location::Cell, pyro::Storage::Array>;
    using Pair      = pyro::Field<Domain, pyro::FP16x2, pyro::Location::Cell, pyro::Storage::Array>;
    using FloatPair = pyro::Field<Domain, pyro::FP32x2, pyro::Location::Cell, pyro::Storage::Linear>;

    using Faces          = pyro::VectorField<Domain, pyro::FP16, pyro::VectorLayout::MAC, pyro::Storage::Aligned32>;
    using Edges          = pyro::VectorField<Domain, pyro::FP32, pyro::VectorLayout::Edge, pyro::Storage::Linear, pyro::PeriodicAxes::X>;
    using Cells          = pyro::VectorField<Domain, pyro::FP32, pyro::VectorLayout::Cell, pyro::Storage::Linear>;
    using PackedCells    = pyro::VectorField<Domain, pyro::FP16x4, pyro::VectorLayout::Cell, pyro::Storage::Array>;
    using Vertices       = pyro::VectorField<Domain, pyro::FP16, pyro::VectorLayout::Vertex, pyro::Storage::Aligned32, pyro::PeriodicAxes::XYZ>;
    using PackedVertices = pyro::VectorField<Domain, pyro::FP32x4, pyro::VectorLayout::Vertex, pyro::Storage::Linear, pyro::PeriodicAxes::XYZ>;

    static_assert(Pressure::storage_box.size() == 10 * 8 * 6 && Pressure::active_box.size() == 8 * 6 * 4);
    static_assert((Pressure::Memory::prefix + Pressure::ReadView::offset({0, 0, 0})) * sizeof(float) % 128 == 0);
    static_assert(Faces::X::active_box.extent.x == 9 && Edges::Y::active_box.extent.x == 8);
    static_assert(Vertices::X::logical_box.size() == 9 * 7 * 5 && Vertices::X::active_box.size() == 8 * 6 * 4);

    __global__ void initialize(Pressure::WriteView pressure, Smoke::WriteView smoke, Pair::WriteView pair, Cells::WriteView cells, Vertices::WriteView vertices, Faces::WriteView faces, Edges::WriteView edges) {
        const int i = threadIdx.x;
        const int j = threadIdx.y;
        const int k = threadIdx.z;
        const float value = i + 2.f * j + 4.f * k;
        pressure.store(i - 1, j, k, value - 1.f);
        smoke.store(i, j, k, value);
        pair.store(i, j, k, {value, -value});
        cells.store(i, j, k, {value, value + 1.f, value + 2.f});
        vertices.store(i, j, k, Domain::index_to_world<pyro::Location::Vertex>({i, j, k}));

        if (i || j || k) return;
        faces.x.store(8, 0, 0, 1.f);
        faces.y.store(0, 6, 0, 2.f);
        faces.z.store(0, 0, 4, 3.f);
        edges.x.store(7, 6, 4, 4.f);
        edges.y.store(7, 5, 4, 5.f);
        edges.z.store(7, 6, 3, 6.f);
    }

    template <typename Read, typename Write>
    __global__ void convert(Read src, Write dst) {
        const int3 index{static_cast<int>(threadIdx.x), static_cast<int>(threadIdx.y), static_cast<int>(threadIdx.z)};
        dst.store(index, src.load(index));
    }

    __global__ void inspect(Pressure::ReadView pressure, Smoke::ReadView smoke, FloatPair::ReadView pair, PackedCells::ReadView cells, PackedVertices::ReadView vertices, Faces::ReadView faces, Edges::ReadView edges, cudaTextureObject_t texture, int* result) {
        int failures = 0;
        const auto expect = [&](bool passed, const char* name) {
            if (passed) return;
            printf("FAIL %s\n", name);
            ++failures;
        };

        constexpr float3 center{1.f, 1.f, 1.f};
        expect(pressure.memory.load(pressure.offset({-1, 0, 0})) == -1.f && pressure.load(0, 1, 1) == 6.f, "ghost and linear offset");
        expect(pyro::Sampler<Pressure>::sample_clamped(pressure, {0.f, 1.f, 1.f}) == 2.5f, "ghost interpolation");
        expect(pyro::Sampler<Pressure>::sample_clamped(pressure, {-2.f, 1.f, 1.f}) == 2.f, "clamp at outer ghost");
        expect(pyro::Sampler<Smoke>::sample_clamped<pyro::Filter::Nearest>(smoke, center) == 7.f, "nearest");
        expect(pyro::Sampler<Smoke>::sample_clamped(smoke, center) == 3.5f, "trilinear");
        expect(pyro::Sampler<Smoke>::sample_texture_trilinear_clamped(texture, center) == 3.5f, "texture trilinear");

        const auto channels = pyro::Sampler<FloatPair>::sample_clamped(pair, center);
        const auto velocity = pyro::Sampler<PackedCells::Packed>::sample_clamped(cells.packed, center);
        const auto world    = vertices.load(1, 1, 1);
        const auto index    = Domain::world_to_index<pyro::Location::Vertex>(world);
        expect(channels.x == 3.5f && channels.y == -3.5f, "FP16x2 to FP32x2");
        expect(velocity.x == 3.5f && velocity.y == 4.5f && velocity.z == 5.5f && velocity.w == 0.f, "cell SoA to packed");
        expect(index.x == 1.f && index.y == 1.f && index.z == 1.f, "vertex packing and coordinates");
        expect(faces.x.load(8, 0, 0) == 1.f && faces.y.load(0, 6, 0) == 2.f && faces.z.load(0, 0, 4) == 3.f, "MAC endpoints");
        expect(edges.x.load(7, 6, 4) == 4.f && edges.y.load(7, 5, 4) == 5.f && edges.z.load(7, 6, 3) == 6.f, "periodic edge storage");
        *result = failures;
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
    Vertices vertices(stream, pool);
    PackedVertices packed_vertices(stream, pool);
    auto result = cuda::make_buffer<int>(stream, pool.as_ref(), 1, cuda::no_init);

    cudaTextureDesc descriptor{};
    for (auto& address : descriptor.addressMode) address = cudaAddressModeClamp;
    descriptor.filterMode = cudaFilterModeLinear;
    descriptor.readMode   = cudaReadModeElementType;
    const pyro::Texture texture{smoke.storage.array, descriptor};

    constexpr dim3 corners{2, 2, 2};
    initialize<<<1, corners, 0, stream.get()>>>(pressure.write_view(), smoke.write_view(), pair.write_view(), cells.write_view(), vertices.write_view(), faces.write_view(), edges.write_view());
    check_cuda(cudaGetLastError());
    convert<<<1, corners, 0, stream.get()>>>(pair.read_view(), float_pair.write_view());
    check_cuda(cudaGetLastError());
    convert<<<1, corners, 0, stream.get()>>>(cells.read_view(), packed_cells.write_view());
    check_cuda(cudaGetLastError());
    convert<<<1, corners, 0, stream.get()>>>(vertices.read_view(), packed_vertices.write_view());
    check_cuda(cudaGetLastError());
    inspect<<<1, 1, 0, stream.get()>>>(pressure.read_view(), smoke.read_view(), float_pair.read_view(), packed_cells.read_view(), packed_vertices.read_view(), faces.read_view(), edges.read_view(), texture.texture, result.data());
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
