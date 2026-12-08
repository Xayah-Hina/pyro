#include "grid/field.cuh"
#include <cstdio>
#include <cuda/stream>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace {
    template <pyro::Location site>
    void show_location(const char* name, const pyro::Grid& grid, int3 index) {
        const auto extent     = grid.extent<site>();
        constexpr auto offset = pyro::LocationTraits<site>::offset;
        const auto p          = grid.index_to_world<site>(index);
        const auto i          = grid.world_to_index<site>(p);
        std::printf("  %-6s extent=(%d,%d,%d) offset=(%g,%g,%g) world=(%g,%g,%g) index=(%g,%g,%g)\n", name, extent.x, extent.y, extent.z, offset.x, offset.y, offset.z, p.x, p.y, p.z, i.x, i.y, i.z);
    }

    constexpr unsigned block_side = 4;

    dim3 blocks_for(int3 n) { return {(n.x + block_side - 1) / block_side, (n.y + block_side - 1) / block_side, (n.z + block_side - 1) / block_side}; }

    void check_launch(const char* kernel) {
        const auto error = cudaGetLastError();
        if (error != cudaSuccess) throw std::runtime_error(std::string(kernel) + ": " + cudaGetErrorString(error));
    }

    __device__ bool thread_index(pyro::StorageBox box, int3& index) {
        const int x = blockIdx.x * blockDim.x + threadIdx.x;
        const int y = blockIdx.y * blockDim.y + threadIdx.y;
        const int z = blockIdx.z * blockDim.z + threadIdx.z;
        if (x >= box.extent.x || y >= box.extent.y || z >= box.extent.z) return false;
        index = {box.first.x + x, box.first.y + y, box.first.z + z};
        return true;
    }

    template <typename Format, pyro::Location site, typename Access>
    __global__ void initialize_field(pyro::FieldView<Format, site, Access> dst) {
        int3 index;
        if (!thread_index(dst.box, index)) return;
        const auto p      = dst.grid.template index_to_world<site>(index);
        const float value = p.x + 2.f * p.y + 4.f * p.z;
        if constexpr (std::is_same_v<typename Format::Value, float>) pyro::store(dst, index, value);
        else pyro::store(dst, index, float4{p.x, p.y, p.z, value});
    }

    template <typename SourceView, typename Format, pyro::Location site, typename Access>
    __global__ void resample_field(SourceView src, pyro::FieldView<Format, site, Access> dst) {
        int3 index;
        if (!thread_index(dst.box, index)) return;
        const auto p = dst.grid.template index_to_world<site>(index);
        pyro::store(dst, index, pyro::sample_clamped(src, p));
    }

    template <pyro::Location site, typename SrcFormat, typename SrcAccess, typename DstFormat, typename DstAccess>
    __global__ void convert_field(pyro::FieldView<SrcFormat, site, SrcAccess> src, pyro::FieldView<DstFormat, site, DstAccess> dst) {
        int3 index;
        if (!thread_index(dst.box, index)) return;
        pyro::store(dst, index, pyro::load(src, index));
    }

    __device__ void print_value(const char* label, float v) { printf("  %s=%g", label, v); }
    __device__ void print_value(const char* label, float4 v) { printf("  %s=(%g,%g,%g,%g)", label, v.x, v.y, v.z, v.w); }

    template <typename View>
    __global__ void print_samples(View src, int3 index, float3 position, float3 outside) {
        print_value("load", pyro::load(src, index));
        print_value("nearest", pyro::sample_clamped<pyro::Filter::Nearest>(src, position));
        print_value("software trilinear", pyro::sample_clamped<pyro::Filter::Trilinear>(src, position));
        if constexpr (requires { pyro::sample_texture_trilinear_clamped(src, position); }) print_value("texture trilinear", pyro::sample_texture_trilinear_clamped(src, position));
        print_value("clamped at storage x-min", pyro::sample_clamped(src, outside));
        printf("\n");
    }

    template <typename Format, pyro::Location site, template <typename> typename Storage>
    void show_field(const char* name, const pyro::Field<Format, site, Storage>& field, cuda::stream_ref stream) {
        const auto n     = field.grid.template extent<site>();
        const auto box   = field.box;
        const auto index = box.first;
        auto p           = field.grid.template index_to_world<site>(index);
        p.x += .1f * field.grid.spacing.x;
        p.y += .35f * field.grid.spacing.y;
        p.z += .6f * field.grid.spacing.z;
        const auto outside = field.grid.template index_to_world<site>({index.x - 1, index.y, index.z});
        std::printf("%s\n  logical=(%d,%d,%d) storage=(%d,%d,%d) first=(%d,%d,%d) payload=%zu bytes\n", name, n.x, n.y, n.z, box.extent.x, box.extent.y, box.extent.z, index.x, index.y, index.z, box.size() * sizeof(typename Format::Element));
        std::printf("  load index=(%d,%d,%d)  sample world=(%g,%g,%g)\n", index.x, index.y, index.z, p.x, p.y, p.z);
        print_samples<<<1, 1, 0, stream.get()>>>(field.read_view(), index, p, outside);
        check_launch("print_samples");
        stream.sync();
    }

    template <typename Access>
    __global__ void write_velocity_smoke(pyro::FieldView<pyro::FP16x4, pyro::Location::Cell, Access> dst) {
        int3 index;
        if (!thread_index(dst.box, index)) return;
        const auto p = dst.grid.template index_to_world<pyro::Location::Cell>(index);
        const float3 velocity{-p.y, p.x, 0.f};
        const float smoke = (index.x + .5f) / dst.grid.resolution.x;
        pyro::store(dst, index, float4{velocity.x, velocity.y, velocity.z, smoke});
    }
}

int main() {
    const pyro::Grid grid{{8, 6, 4}, {-2.f, 1.f, 3.f}, {.5f, .25f, 1.f}};
    const cuda::device_ref device{0};
    cuda::device_memory_pool pool{device};
    cuda::stream stream{device};
    const dim3 threads{block_side, block_side, block_side};

    pyro::Field<pyro::FP16x4, pyro::Location::Cell, pyro::Array> velocity_smoke(grid);
    write_velocity_smoke<<<blocks_for(velocity_smoke.box.extent), threads, 0, stream.get()>>>(velocity_smoke.write_view());
    check_launch("write_velocity_smoke (array)");
    show_field("Cell FP16x4 array: (velocity.x, velocity.y, velocity.z, smoke)", velocity_smoke, stream);

    pyro::Field<pyro::FP16x4, pyro::Location::Cell, pyro::Linear> linear_velocity_smoke(grid, stream, pool);
    write_velocity_smoke<<<blocks_for(linear_velocity_smoke.box.extent), threads, 0, stream.get()>>>(linear_velocity_smoke.write_view());
    check_launch("write_velocity_smoke (linear)");
    show_field("Same cell values and sample position / FP16x4 linear", linear_velocity_smoke, stream);

    const int3 index{2, 1, 1};
    std::puts("Grid geometry at index (2,1,1)");
    show_location<pyro::Location::Cell>("Cell", grid, index);
    show_location<pyro::Location::Vertex>("Vertex", grid, index);
    show_location<pyro::Location::FaceX>("FaceX", grid, index);
    show_location<pyro::Location::FaceY>("FaceY", grid, index);
    show_location<pyro::Location::FaceZ>("FaceZ", grid, index);
    show_location<pyro::Location::EdgeX>("EdgeX", grid, index);
    show_location<pyro::Location::EdgeY>("EdgeY", grid, index);
    show_location<pyro::Location::EdgeZ>("EdgeZ", grid, index);

    const auto initialize_and_show = [&](const char* name, auto& field) {
        initialize_field<<<blocks_for(field.box.extent), threads, 0, stream.get()>>>(field.write_view());
        check_launch("initialize_field");
        show_field(name, field, stream);
    };

    pyro::Field<pyro::FP32, pyro::Location::Cell, pyro::Linear> cell_scalar(grid, stream, pool);
    pyro::Field<pyro::FP16, pyro::Location::FaceX, pyro::Linear> face_x(grid, stream, pool);
    pyro::Field<pyro::FP16, pyro::Location::FaceY, pyro::Linear> face_y(grid, stream, pool);
    pyro::Field<pyro::FP16, pyro::Location::FaceZ, pyro::Linear> face_z(grid, stream, pool);
    initialize_and_show("Cell scalar / FP32 linear", cell_scalar);
    initialize_and_show("FaceX scalar / FP16 linear", face_x);
    initialize_and_show("FaceY scalar / FP16 linear", face_y);
    initialize_and_show("FaceZ scalar / FP16 linear", face_z);

    const auto n = grid.resolution;
    const pyro::StorageBox ghost_box{{-1, -1, -1}, {n.x + 2, n.y + 2, n.z + 2}};
    pyro::Field<pyro::FP16, pyro::Location::Cell, pyro::Array> ghost_array(grid, ghost_box);
    pyro::Field<pyro::FP32x4, pyro::Location::Cell, pyro::Linear> cell_channels(grid, stream, pool);
    initialize_and_show("Cell scalar / FP16 array with one ghost layer", ghost_array);
    const auto local = ghost_box.local_index({0, 0, 0});
    std::printf("  Ghost box: grid (0,0,0) -> local (%d,%d,%d), linear index %zu\n", local.x, local.y, local.z, ghost_box.linear_index({0, 0, 0}));
    initialize_and_show("Cell channels / FP32x4 linear", cell_channels);

    const pyro::StorageBox compact_vertices{{0, 0, 0}, n};
    pyro::Field<pyro::FP32, pyro::Location::Vertex, pyro::Array> vertex_scalar(grid, compact_vertices);
    initialize_and_show("Vertex scalar / FP32 array with compact vertex storage", vertex_scalar);

    pyro::Field<pyro::FP32, pyro::Location::Cell, pyro::Linear> ghost_linear(grid, ghost_box, stream, pool);
    pyro::Field<pyro::FP16x4, pyro::Location::Vertex, pyro::Linear> vertex_velocity_smoke(grid, stream, pool);
    initialize_and_show("Cell scalar / FP32 linear with one ghost layer", ghost_linear);
    resample_field<<<blocks_for(vertex_velocity_smoke.box.extent), threads, 0, stream.get()>>>(velocity_smoke.read_view(), vertex_velocity_smoke.write_view());
    check_launch("resample_field (cell to vertex)");
    show_field("Velocity and smoke / cell FP16x4 array -> vertex FP16x4 linear", vertex_velocity_smoke, stream);

    pyro::Field<pyro::FP32x4, pyro::Location::Vertex, pyro::Array> vertex_velocity_smoke_fp32(grid);
    convert_field<<<blocks_for(vertex_velocity_smoke_fp32.box.extent), threads, 0, stream.get()>>>(vertex_velocity_smoke.read_view(), vertex_velocity_smoke_fp32.write_view());
    check_launch("convert_field (linear to array)");
    show_field("Vertex velocity and smoke / FP16x4 linear -> FP32x4 array", vertex_velocity_smoke_fp32, stream);

    pyro::Field<pyro::FP32, pyro::Location::EdgeX, pyro::Linear> edge_scalar(grid, stream, pool);
    initialize_and_show("EdgeX scalar / FP32 linear", edge_scalar);
}
