#ifndef PYRO_FLUID_STATE_CUH
#define PYRO_FLUID_STATE_CUH
#include "../grid/vector_field.cuh"
#include <concepts>
#include <cuda/memory_pool>
#include <cuda/stream>
#include <optional>

namespace pyro {
    namespace detail {
        inline constexpr int intermediate_slot = 2;
        inline constexpr int split_slot        = 3;
    }

    template <typename FieldType, bool staged>
    struct FieldSlots {
        using Field = FieldType;
        static constexpr bool stage_coupled = staged;

        FieldType* slots;
        std::optional<FieldType> middle, half;

        FieldSlots(FieldType (&fields)[2], bool multi, cuda::stream_ref stream, cuda::device_memory_pool& pool)
            : slots(fields) {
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
            const int slot = StageField<Slots> ? stage : current;
            if constexpr (ManagedField<Slots>)
                if (slot == current && fields.half) return fields.half->read_view();
            return fields[slot].read_view();
        }
    }

    template <typename Faces>
        requires (Faces::vector_layout == VectorLayout::MAC)
    struct PrescribedState {
        using Domain                     = typename Faces::Domain;
        using Velocity                   = Faces;
        using FaceVelocity               = Faces;
        static constexpr auto periodic   = Faces::periodic;
        static constexpr bool prescribed = true;

        Faces carrier;
        int current{};

        PrescribedState(cuda::stream_ref stream, cuda::device_memory_pool& pool)
            : carrier(stream, pool) {}
    };

    template <typename Faces>
        requires (Faces::vector_layout == VectorLayout::MAC)
    struct MacState {
        using Domain                     = typename Faces::Domain;
        using Velocity                   = Faces;
        using FaceVelocity               = Faces;
        static constexpr auto periodic   = Faces::periodic;
        static constexpr bool prescribed = false;

        Faces face[2];
        int current{};

        MacState(cuda::stream_ref stream, cuda::device_memory_pool& pool)
            : face{{stream, pool}, {stream, pool}} {}
    };

    template <typename Cells, typename Faces>
        requires (Cells::vector_layout == VectorLayout::Cell && Faces::vector_layout == VectorLayout::MAC) && std::same_as<typename Cells::Domain, typename Faces::Domain> && (Cells::periodic == Faces::periodic)
    struct CellState {
        using Domain                     = typename Cells::Domain;
        using Velocity                   = Cells;
        using FaceVelocity               = Faces;
        static constexpr auto periodic   = Faces::periodic;
        static constexpr bool prescribed = false;

        Cells cell[2];
        Faces face[2];
        int current{};

        CellState(cuda::stream_ref stream, cuda::device_memory_pool& pool)
            : cell{{stream, pool}, {stream, pool}},
              face{{stream, pool}, {stream, pool}} {}
    };
}
#endif
