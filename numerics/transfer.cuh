#ifndef PYRO_NUMERICS_TRANSFER_CUH
#define PYRO_NUMERICS_TRANSFER_CUH
#include "../grid/field.cuh"
#include "../grid/vector_field.cuh"
#include <concepts>
#include <cuda/std/array>
#include <cuda/std/bit>
#include <cuda/stream>
#include <cuda_runtime.h>
#include <type_traits>

namespace pyro {
    namespace detail {
        inline constexpr dim3 transfer_threads{32, 4, 2};

        template <typename Scheme, Axis axis, typename Read, typename Write, typename... BC>
        __global__ void transfer_field(Read src, Write dst, BC... bc) {
            constexpr auto n = Write::Lattice::active_box.extent;
            constexpr auto block = transfer_threads;
            constexpr auto site = Write::Lattice::location;
            const int i = blockIdx.x * block.x + threadIdx.x;
            const int j = blockIdx.y * block.y + threadIdx.y;
            const int k = blockIdx.z * block.z + threadIdx.z;
            if constexpr (n.x % block.x != 0) if (i >= n.x) return;
            if constexpr (n.y % block.y != 0) if (j >= n.y) return;
            if constexpr (n.z % block.z != 0) if (k >= n.z) return;
            const int3 index{i, j, k};
            if constexpr (std::same_as<typename Read::FieldType::Value, typename Write::FieldType::Value>) dst.store(index, Scheme::template at<site>(src, index, bc...));
            else dst.store(index, Scheme::template component<axis, site>(src, index, bc...));
        }
    }

    template <int accuracy>
        requires (accuracy == 2 || accuracy == 4)
    struct Transfer {
        static constexpr int radius = accuracy / 2;

        template <Location source, Location destination, typename Read>
        __device__ static auto stencil(int3 index, const Read& read) {
            return line<source, destination, Axis::Z>(index.z, [&](int k) {
                return line<source, destination, Axis::Y>(index.y, [&](int j) {
                    return line<source, destination, Axis::X>(index.x, [&](int i) { return read(int3{i, j, k}); });
                });
            });
        }

        template <Location destination, typename View, typename... BC>
        __device__ static auto at(View field, int3 index, const BC&... bc) {
            if constexpr (std::is_void_v<typename View::Lattice>) {
                return float3{component<Axis::X, destination>(field, index, bc...),
                              component<Axis::Y, destination>(field, index, bc...),
                              component<Axis::Z, destination>(field, index, bc...)};
            } else return gather<destination>(field, index, bc...);
        }

        template <Axis axis, Location destination, typename View, typename... BC>
            requires std::same_as<typename View::FieldType::Value, float3>
        __device__ static float component(View field, int3 index, const BC&... bc) {
            if constexpr (std::is_void_v<typename View::Lattice>) {
                if constexpr (axis == Axis::X) return at<destination>(field.x, index, bc[0]...);
                if constexpr (axis == Axis::Y) return at<destination>(field.y, index, bc[1]...);
                if constexpr (axis == Axis::Z) return at<destination>(field.z, index, bc[2]...);
            } else return gather<destination, true, axis>(field, index, bc...);
        }

        template <typename Read, typename Write, typename... BC>
            requires detail::SameGrid<Read, Write> && std::same_as<typename Read::FieldType::Value, typename Write::FieldType::Value>
        static void apply(Read src, Write dst, cuda::stream_ref stream, const BC&... bc) {
            const auto launch = [&]<Axis axis>(auto target) {
                constexpr auto n = decltype(target)::Lattice::active_box.extent;
                constexpr auto block = detail::transfer_threads;
                constexpr dim3 blocks{(n.x + block.x - 1) / block.x, (n.y + block.y - 1) / block.y, (n.z + block.z - 1) / block.z};
                detail::transfer_field<Transfer, axis><<<blocks, block, 0, stream.get()>>>(src, target, bc...);
            };
            if constexpr (std::is_void_v<typename Write::Lattice>) {
                launch.template operator()<Axis::X>(dst.x);
                launch.template operator()<Axis::Y>(dst.y);
                launch.template operator()<Axis::Z>(dst.z);
            } else launch.template operator()<Axis::X>(dst);
        }

    private:
        template <Location source, Location destination, Axis axis>
        static constexpr bool shifted = ((static_cast<int>(source) ^ static_cast<int>(destination)) & (1 << static_cast<int>(axis))) != 0;

        template <Location source, Axis axis>
        static constexpr int first = ((static_cast<int>(source) >> static_cast<int>(axis)) & 1) - radius;

        template <Location source, Location destination, Axis axis, typename Read>
        __device__ static auto line(int index, const Read& read) {
            if constexpr (!shifted<source, destination, axis>) {
                return read(index);
            } else {
                using Value = decltype(read(index));
                constexpr int channels = sizeof(Value) / sizeof(float);
                using Components = cuda::std::array<float, channels>;
                const int i = index + first<source, axis>;
                const auto left  = cuda::std::bit_cast<Components>(read(i + radius - 1));
                const auto right = cuda::std::bit_cast<Components>(read(i + radius));
                Components result;
                if constexpr (accuracy == 2) {
                    #pragma unroll
                    for (int c = 0; c < channels; ++c) result[c] = .5f * (left[c] + right[c]);
                } else {
                    const auto far_left  = cuda::std::bit_cast<Components>(read(i));
                    const auto far_right = cuda::std::bit_cast<Components>(read(i + 3));
                    #pragma unroll
                    for (int c = 0; c < channels; ++c) result[c] = (9.f * (left[c] + right[c]) - (far_left[c] + far_right[c])) * .0625f;
                }
                return cuda::std::bit_cast<Value>(result);
            }
        }

        template <Location destination, bool single = false, Axis axis = Axis::X, typename View, typename... BC>
        __device__ static auto gather(View field, int3 index, const BC&... bc) {
            using Lattice = typename View::Lattice;
            using Geometry = FieldAxis<Lattice, axis>;
            constexpr auto source = Lattice::location;
            const auto select = [](auto value) {
                if constexpr (single) return Geometry::component(value);
                else return value;
            };

            if constexpr (sizeof...(BC) != 0) {
                const auto inside = [&]<Axis a>() {
                    using Direction = FieldAxis<Lattice, a>;
                    const int i = Direction::component(index);
                    if constexpr (shifted<source, destination, a>) return i + first<source, a> >= 0 && i + first<source, a> + accuracy <= Direction::count;
                    else return static_cast<unsigned>(i) < Direction::count;
                };
                if (!inside.template operator()<Axis::X>() || !inside.template operator()<Axis::Y>() || !inside.template operator()<Axis::Z>()) {
                    const auto extended = [&](const auto& boundary, const auto& values) {
                        return stencil<source, destination>(index, [&](int3 p) { return select(boundary.load(field, p, values)); });
                    };
                    return extended(bc...);
                }
            }

            if constexpr (requires { field.x; }) {
                if constexpr (single) return at<destination>(Geometry::component(field), index);
                else return float3{at<destination>(field.x, index), at<destination>(field.y, index), at<destination>(field.z, index)};
            } else if constexpr (Lattice::layout != Storage::Array) {
                const auto view = [&] {
                    if constexpr (requires { field.packed; }) return field.packed;
                    else return field;
                }();
                const int base = view.offset(index);
                return stencil<source, destination>({}, [&](int3 delta) {
                    const auto value = view.memory.load(base + delta.x + delta.y * Lattice::Memory::stride_y + delta.z * Lattice::Memory::stride_z);
                    if constexpr (requires { field.packed; }) return select(float3{value.x, value.y, value.z});
                    else return value;
                });
            } else return stencil<source, destination>(index, [&](int3 p) { return select(field.load(p)); });
        }
    };
}
#endif
