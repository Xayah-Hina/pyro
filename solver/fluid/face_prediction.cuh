#ifndef PYRO_SOLVER_FLUID_FACE_PREDICTION_CUH
#define PYRO_SOLVER_FLUID_FACE_PREDICTION_CUH
#include "flow_boundary.cuh"
#include "solver/core/block.cuh"
#include "solver/grid/boundary.cuh"
#include "solver/grid/field.cuh"
#include "solver/grid/grid.cuh"
#include "solver/grid/types.cuh"
#include "solver/numerics/transfer.cuh"
#include <cstddef>
#include <cuda/launch>
#include <cuda/stream>

namespace pyro {
    enum struct FaceReconstruction { Reconstruct, Increment, Save, Restore };

    template <typename Cells, typename Faces>
    struct FaceHistory {
        Cells base, input;
        Faces base_faces, input_faces;
        float blend;
    };

    namespace detail {
        template <Axis axis, typename Cells>
        __device__ float predict_face(Cells cells, int3 face, unsigned fixed, const BoundaryValues<float>& values) {
            using Geometry      = FieldAxis<typename Cells::Lattice, axis>;
            constexpr auto site = static_cast<Location>(1 << static_cast<int>(axis));
            const int i         = Geometry::component(face);
            if (i > 0 && i < Geometry::length) return Transfer<2>::template component<axis, site>(cells, face);
            const bool high = i != 0;
            const auto side = high ? Side::High : Side::Low;
            if (fixed & FlowFace::bit(axis, side)) return FlowFace::normal_sign(side) * values.at(axis, side);
            if (high) --Geometry::component(face);
            if constexpr (!Cells::FieldType::is_packed) return Geometry::component(cells).load(face);
            else {
                const auto value = cells.load(face);
                return Geometry::component(value);
            }
        }

        template <FaceReconstruction mode, typename Cells, typename Faces, typename History>
        __global__ void reconstruct_faces(Block3D::Config config, Cells cells, Faces faces, unsigned fixed, BoundaryValues<float> values, History history) {
            const int3 index = cuda::gpu_thread.index_as<int>(cuda::grid, config);
            if (!Block3D::contains(index, Cells::FieldType::Domain::resolution)) return;

            const auto write = [&]<Axis axis>(auto face) {
                using Geometry   = FieldAxis<typename Cells::Lattice, axis>;
                const auto store = [&](int3 p) {
                    const auto predict = [&](auto src) { return predict_face<axis>(src, p, fixed, values); };
                    float value        = predict(cells);
                    if constexpr (mode != FaceReconstruction::Reconstruct) {
                        const int i = Geometry::component(p);
                        if ((i == 0 || i == Geometry::length) && (fixed & FlowFace::bit(axis, i ? Side::High : Side::Low))) {
                            face.store(p, value);
                            return;
                        }
                        if constexpr (mode == FaceReconstruction::Save) value = face.load(p) - value;
                        if constexpr (mode == FaceReconstruction::Restore) value += face.load(p);
                        if constexpr (mode == FaceReconstruction::Increment) {
                            const float a = Geometry::component(history.base_faces).load(p) - predict(history.base);
                            if (history.blend == 0.f) value += a;
                            else {
                                const float b = Geometry::component(history.input_faces).load(p) - predict(history.input);
                                value += fmaf(history.blend, b - a, a);
                            }
                        }
                    }
                    face.store(p, value);
                };

                store(index);
                if (Geometry::component(index) == Geometry::length - 1) {
                    int3 end = index;
                    ++Geometry::component(end);
                    store(end);
                }
            };

            write.template operator()<Axis::X>(faces.x);
            write.template operator()<Axis::Y>(faces.y);
            write.template operator()<Axis::Z>(faces.z);
        }
    }

    template <FaceReconstruction mode, typename Cells, typename Faces, typename History = std::nullptr_t>
    void reconstruct_faces(Cells cells, Faces faces, const FlowBoundary& boundary, const BoundaryValues<float>& values, cuda::stream_ref stream, History history = nullptr) {
        constexpr auto config = Block3D::config(Cells::FieldType::Domain::resolution);
        cuda::launch(stream, config, detail::reconstruct_faces<mode, Cells, Faces, History>, cells, faces, boundary.fixed, boundary.velocity_values(values), history);
    }
}
#endif
