#ifndef PYRO_SOLVER_STEP_STATE_CUH
#define PYRO_SOLVER_STEP_STATE_CUH
#include "solver/fluid/advection_boundary.cuh"
#include "solver/fluid/integration.cuh"
#include "solver/fluid/source.cuh"
#include "solver/grid/types.cuh"
#include "solver/grid/vector_field.cuh"
#include "types.cuh"
#include <array>
#include <concepts>
#include <cuda/memory_pool>
#include <cuda/stream>
#include <optional>

namespace pyro {
    struct StepTime {
        double start;
        float dt;

        double at(float fraction) const { return start + fraction * dt; }
    };

    struct StageInput {
        StepTime time;
        StageCoefficients scheme;
        int index, base_slot, input_slot, output_slot;
        bool last;

        float dt() const { return scheme.scale * time.dt; }
    };

    namespace detail {
        inline constexpr int intermediate_slot = 2;
        inline constexpr int split_slot        = 3;
    }

    template <typename FieldType, bool staged>
    struct FieldState {
        using Field                         = FieldType;
        static constexpr bool stage_coupled = staged;

        FieldType slots[2];
        std::optional<FieldType> middle, half;
        AdvectionValues<typename FieldType::Value> exterior{};
        std::optional<Dissipation> decay;
        std::array<std::optional<Texture>, 2> textures;

        FieldState(bool multi, cuda::stream_ref stream, cuda::device_memory_pool& pool)
            : slots{{stream, pool}, {stream, pool}} {
            if constexpr (staged)
                if (multi) middle.emplace(stream, pool);
        }

        FieldType& operator[](int i) { return i == detail::intermediate_slot ? *middle : slots[i]; }
        const FieldType& operator[](int i) const { return i == detail::intermediate_slot ? *middle : slots[i]; }
    };

    template <typename Slots>
    concept ManagedField = requires { Slots::stage_coupled; };

    template <typename Slots>
    concept StageField = ManagedField<Slots> && Slots::stage_coupled;

    namespace detail {
        template <typename Slots>
        auto transport_input(const Slots& fields, int current, int stage) {
            const int slot = StageField<Slots> && stage != split_slot ? stage : current;
            if constexpr (ManagedField<Slots>)
                if (slot == current && fields.half) return fields.half->read_view();
            return fields[slot].read_view();
        }
    }

    template <typename Faces>
        requires (Faces::vector_layout == VectorLayout::MAC)
    struct MacState {
        using Domain              = typename Faces::Domain;
        using Velocity            = Faces;
        using FaceVelocity        = Faces;
        static constexpr bool mac = true;

        Faces face[2];
        std::optional<Faces> intermediate_faces, split_faces;
        int current{};

        MacState(cuda::stream_ref stream, cuda::device_memory_pool& pool)
            : face{{stream, pool}, {stream, pool}} {}

        Faces& faces(int slot) {
            if (slot == detail::split_slot) return *split_faces;
            if (slot == detail::intermediate_slot) return *intermediate_faces;
            return face[slot];
        }

        Faces& velocity(int slot) { return faces(slot); }
    };

    template <typename Cells, typename Faces>
        requires (Cells::vector_layout == VectorLayout::Cell && Faces::vector_layout == VectorLayout::MAC) && std::same_as<typename Cells::Domain, typename Faces::Domain>
    struct CellState {
        using Domain              = typename Cells::Domain;
        using Velocity            = Cells;
        using FaceVelocity        = Faces;
        static constexpr bool mac = false;

        FacePrediction face_prediction{};
        Cells cell[2];
        Faces face[2];
        std::optional<Cells> intermediate_cells, split_cells;
        std::optional<Faces> intermediate_faces, split_faces;
        int current{};

        CellState(cuda::stream_ref stream, cuda::device_memory_pool& pool)
            : cell{{stream, pool}, {stream, pool}},
              face{{stream, pool}, {stream, pool}} {}

        Faces& faces(int slot) {
            if (slot == detail::split_slot) return *split_faces;
            if (slot == detail::intermediate_slot) return *intermediate_faces;
            return face[slot];
        }

        Cells& velocity(int slot) {
            if (slot == detail::split_slot) return *split_cells;
            if (slot == detail::intermediate_slot) return *intermediate_cells;
            return cell[slot];
        }
    };
}
#endif
