#ifndef PYRO_SOLVER_STEP_STATE_CUH
#define PYRO_SOLVER_STEP_STATE_CUH
#include "solver/fluid/flow_boundary.cuh"
#include "solver/fluid/integration.cuh"
#include "solver/fluid/types.cuh"
#include "solver/grid/boundary.cuh"
#include "solver/grid/types.cuh"
#include <concepts>
#include <cuda/memory_pool>
#include <cuda/stream>
#include <optional>
#include <type_traits>

namespace pyro {
    enum struct Splitting : unsigned char { Lie, Strang };
    enum struct FacePrediction { Reconstruct, Incremental, Independent };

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

    template <typename FieldType, bool staged = false>
    struct FieldState {
        using Field                         = FieldType;
        static constexpr bool stage_coupled = staged;

        FieldType slots[2];
        std::optional<FieldType> intermediate, split;
        TransportValues<typename FieldType::Value> exterior{};

        FieldState(cuda::stream_ref stream, cuda::device_memory_pool& pool)
            : slots{{stream, pool}, {stream, pool}} {}

        FieldType& operator[](int slot) {
            if (slot == detail::split_slot) return *split;
            if (slot == detail::intermediate_slot) return *intermediate;
            return slots[slot];
        }
        const FieldType& operator[](int slot) const {
            if (slot == detail::split_slot) return *split;
            if (slot == detail::intermediate_slot) return *intermediate;
            return slots[slot];
        }
    };

    template <typename Slots>
    concept ManagedField = requires { Slots::stage_coupled; };

    template <typename Slots>
    concept StageField = ManagedField<Slots> && Slots::stage_coupled;

    namespace detail {
        template <typename Slots>
        auto transport_input(const Slots& fields, int current, int input_slot) {
            const int slot = StageField<Slots> && input_slot != split_slot ? input_slot : current;
            if constexpr (ManagedField<Slots>)
                if (slot == current && fields.split) return fields.split->read_view();
            return fields[slot].read_view();
        }

        template <typename Cells, typename Faces>
        struct CellSlot {
            Cells velocity;
            Faces faces;

            CellSlot(cuda::stream_ref stream, cuda::device_memory_pool& pool)
                : velocity(stream, pool),
                  faces(stream, pool) {}
        };

        template <typename Cells>
        struct CellSlot<Cells, void> {
            Cells velocity;
            BoundaryValues<float> normal{};

            CellSlot(cuda::stream_ref stream, cuda::device_memory_pool& pool)
                : velocity(stream, pool) {}
        };
    }

    template <typename Vector, typename Faces = void>
        requires ((Vector::vector_layout == VectorLayout::MAC && std::is_void_v<Faces>) || (Vector::vector_layout == VectorLayout::Cell && (std::is_void_v<Faces> || (Faces::vector_layout == VectorLayout::MAC && std::same_as<typename Vector::Domain, typename Faces::Domain>) )))
    struct VelocityState {
        using Domain                              = typename Vector::Domain;
        using Velocity                            = Vector;
        using Carrier                             = std::conditional_t<std::is_void_v<Faces>, Vector, Faces>;
        static constexpr auto arrangement         = Vector::vector_layout == VectorLayout::MAC ? GridArrangement::MAC : std::is_void_v<Faces> ? GridArrangement::CellVertex : GridArrangement::CellFace;
        static constexpr bool has_auxiliary_faces = arrangement == GridArrangement::CellFace;
        using Slot                                = std::conditional_t<arrangement == GridArrangement::MAC, Vector, detail::CellSlot<Vector, Faces>>;

        Slot slots[2];
        std::optional<Slot> intermediate, split;
        int current{};
        const FacePrediction face_prediction = FacePrediction::Reconstruct;

        VelocityState(cuda::stream_ref stream, cuda::device_memory_pool& pool)
            requires (!has_auxiliary_faces)
            : slots{{stream, pool}, {stream, pool}} {}
        VelocityState(FacePrediction prediction, cuda::stream_ref stream, cuda::device_memory_pool& pool)
            requires has_auxiliary_faces
            : slots{{stream, pool}, {stream, pool}},
              face_prediction(prediction) {}

        Slot& operator[](int slot) {
            if (slot == detail::split_slot) return *split;
            if (slot == detail::intermediate_slot) return *intermediate;
            return slots[slot];
        }

        Vector& velocity(int slot) {
            if constexpr (arrangement == GridArrangement::MAC) return (*this)[slot];
            else return (*this)[slot].velocity;
        }

        Carrier& carrier(int slot) {
            if constexpr (has_auxiliary_faces) return (*this)[slot].faces;
            else return velocity(slot);
        }

        auto trace_velocity(int slot) {
            if constexpr (arrangement == GridArrangement::CellVertex) return CellCarrier<typename Vector::ReadView>{velocity(slot).read_view(), (*this)[slot].normal};
            else return carrier(slot).read_view();
        }

        bool advances_faces() const { return has_auxiliary_faces && face_prediction == FacePrediction::Independent; }
    };
}
#endif
