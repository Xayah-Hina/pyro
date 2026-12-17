#ifndef PYRO_SOLVER_INITIALIZATION_CUH
#define PYRO_SOLVER_INITIALIZATION_CUH
#include "config.cuh"
#include "solver/fluid/source_region.cuh"
#include "solver/grid/control_volume.cuh"
#include "solver/grid/field.cuh"
#include <concepts>
#include <cstring>
#include <cuda/buffer>
#include <cuda/memory_pool>
#include <cuda/stream>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace pyro {
    namespace detail {
        struct AnalyticRegion {
            float3 center, radii;
            float width;

            static AnalyticRegion at(const Geometry& geometry, double time) {
                const auto c = geometry.center.at(time);
                const auto r = geometry.radii.at(time);
                return {{c[0], c[1], c[2]}, {r[0], r[1], r[2]}, geometry.width.at(time)};
            }

            template <Shape shape, Falloff profile>
            __host__ __device__ auto make() const {
                if constexpr (shape == Shape::Sphere) return Sphere<profile>{center, radii.x, width};
                else if constexpr (shape == Shape::Box) return Box<profile>{center, radii, width};
                else if constexpr (shape == Shape::CylinderX) return Cylinder<profile, Axis::X>{center, radii.y, radii.x, width};
                else if constexpr (shape == Shape::CylinderY) return Cylinder<profile, Axis::Y>{center, radii.x, radii.y, width};
                else if constexpr (shape == Shape::CylinderZ) return Cylinder<profile, Axis::Z>{center, radii.x, radii.z, width};
            }

            template <Falloff profile>
            __device__ float evaluate(Shape shape, float3 point) const {
                if (shape == Shape::Sphere) return make<Shape::Sphere, profile>()(point);
                if (shape == Shape::Box) return make<Shape::Box, profile>()(point);
                if (shape == Shape::CylinderX) return make<Shape::CylinderX, profile>()(point);
                if (shape == Shape::CylinderY) return make<Shape::CylinderY, profile>()(point);
                return make<Shape::CylinderZ, profile>()(point);
            }
        };

        struct InitialData {
            float4 value;
            const float* samples;
            int stride, offset;
            Shape shape;
            Falloff falloff;
            AnalyticRegion region;
            const float* mask;

            template <typename Write>
            __device__ static void run(int3 p, Write dst, InitialData data) {
                constexpr auto n = Write::Lattice::active_box.extent;
                const int index  = (p.z * n.y + p.y) * n.x + p.x;
                float scale      = 1.f;
                if (data.shape == Shape::Mask) {
                    scale = detail::source_value<typename Write::Lattice>(typename Field<typename Write::Lattice::Domain, FP32, Location::Cell, Storage::Linear, NoGhost>::ReadView{{data.mask}}, p);
                } else if (data.shape != Shape::Uniform) {
                    const auto pos = Write::Lattice::Domain::template index_to_world<Write::Lattice::location>(p);
                    if (data.falloff == Falloff::Hard) scale = data.region.evaluate<Falloff::Hard>(data.shape, pos);
                    else if (data.falloff == Falloff::Linear) scale = data.region.evaluate<Falloff::Linear>(data.shape, pos);
                    else scale = data.region.evaluate<Falloff::Smoothstep>(data.shape, pos);
                }
                const auto load = [&](int i, float v) { return scale * (data.samples ? data.samples[data.offset + data.stride * index + i] : v); };
                const auto a    = data.value;
                if constexpr (std::same_as<typename Write::FieldType::Value, float>) dst.store(p, load(0, a.x));
                else if constexpr (std::same_as<typename Write::FieldType::Value, float2>) dst.store(p, {load(0, a.x), load(1, a.y)});
                else if constexpr (std::same_as<typename Write::FieldType::Value, float3>) dst.store(p, {load(0, a.x), load(1, a.y), load(2, a.z)});
                else dst.store(p, {load(0, a.x), load(1, a.y), load(2, a.z), load(3, a.w)});
            }
        };

        struct CopyField {
            template <typename Read, typename Write>
            __device__ static void run(int3 p, Read src, Write dst) {
                dst.store(p, src.load(p));
            }
        };
    }

    template <typename Cell>
    struct Initialization {
        Initialization(const std::vector<Geometry>& geometry, cuda::stream_ref stream, cuda::device_memory_pool& pool)
            : geometry(geometry),
              stream(stream),
              pool(pool),
              masks(geometry.size()) {
            for (unsigned id = 0; id < geometry.size(); ++id) {
                const auto& g = geometry[id];
                if (g.shape != Shape::Mask) continue;
                auto& mask = masks[id].emplace(stream, pool);
                if (g.mask.size() != Cell::active_box.size()) throw std::runtime_error("Incorrect mask sample count");
                const auto result = cudaMemcpyAsync(mask.write_view().memory.data, g.mask.data(), Cell::Memory::byte_count, cudaMemcpyHostToDevice, stream.get());
                if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
            }
        }

        template <Shape shape, Falloff falloff>
        auto region(unsigned id, double time) const {
            if constexpr (shape == Shape::Mask) return masks[id]->read_view();
            else return detail::AnalyticRegion::at(geometry[id], time).make<shape, falloff>();
        }

        template <typename F, typename Data>
        void apply(F& dst, const Data& data) const {
            constexpr bool split = std::is_void_v<typename F::WriteView::Lattice>;
            detail::InitialData init{.stride = split ? 1 : field_channels<F>, .shape = Shape::Uniform};
            const std::vector<float>* samples = nullptr;
            if constexpr (std::same_as<Data, InitialConfig>) {
                samples           = std::get_if<std::vector<float>>(&data);
                const auto* value = std::get_if<std::array<float, 4>>(&data);
                if (const auto* masked = std::get_if<GeometricInitial>(&data)) {
                    value         = &masked->value;
                    const auto& g = geometry[masked->geometry];
                    init.shape    = g.shape;
                    init.falloff  = g.falloff;
                    if (g.shape == Shape::Mask) init.mask = masks[masked->geometry]->read_view().memory.data;
                    else init.region = detail::AnalyticRegion::at(g, 0.);
                }
                if (value) std::memcpy(&init.value, value->data(), sizeof(init.value));
            } else if constexpr (std::same_as<Data, float>) init.value.x = data;
            else samples = &data;

            cuda::buffer<float, cuda::mr::device_accessible> buffer(stream, pool.as_ref());
            if (samples) {
                constexpr auto count = [] {
                    if constexpr (split) return F::X::active_box.size() + F::Y::active_box.size() + F::Z::active_box.size();
                    else return F::WriteView::Lattice::active_box.size() * field_channels<F>;
                }();
                if (samples->size() != count) throw std::runtime_error("Incorrect field sample count");
                buffer      = cuda::make_buffer<float>(stream, pool.as_ref(), count, cuda::no_init);
                auto status = cudaMemcpyAsync(buffer.data(), samples->data(), sizeof(float) * count, cudaMemcpyHostToDevice, stream.get());
                if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
                init.samples = buffer.data();
            }
            if constexpr (split) {
                ControlVolume<typename F::X>::template launch<detail::InitialData>(stream, dst.x.write_view(), init);
                init.offset += int(F::X::active_box.size());
                init.value.x = init.value.y;
                ControlVolume<typename F::Y>::template launch<detail::InitialData>(stream, dst.y.write_view(), init);
                init.offset += int(F::Y::active_box.size());
                init.value.x = init.value.z;
                ControlVolume<typename F::Z>::template launch<detail::InitialData>(stream, dst.z.write_view(), init);
            } else ControlVolume<typename F::WriteView::Lattice>::template launch<detail::InitialData>(stream, dst.write_view(), init);
        }

    private:
        const std::vector<Geometry>& geometry;
        cuda::stream_ref stream;
        cuda::device_memory_pool& pool;
        std::vector<std::optional<Cell>> masks;
    };
}
#endif
