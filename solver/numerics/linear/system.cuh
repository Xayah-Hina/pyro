#ifndef PYRO_SOLVER_NUMERICS_LINEAR_SYSTEM_CUH
#define PYRO_SOLVER_NUMERICS_LINEAR_SYSTEM_CUH
#include "solver/core/memory.cuh"
#include "solver/grid/field.cuh"
#include "solver/grid/types.cuh"
#include <cfloat>
#include <cmath>
#include <concepts>

namespace pyro::detail {
    template <typename View, typename Domain, Location site, bool writable>
    concept LinearVector = FieldView<View, writable> && OnGrid<View, Domain> && std::same_as<typename View::FieldType::Format, FP32> && (View::FieldType::location == site && View::FieldType::layout != Storage::Array);

    template <typename Field, typename Matrix>
    concept LinearSolution = requires(Field& field) {
        { field.read_view() } -> LinearVector<typename Matrix::Domain, Matrix::site, false>;
        { field.write_view() } -> LinearVector<typename Matrix::Domain, Matrix::site, true>;
    };

    __device__ inline bool incompatible_mode(double sum, double norm) { return fabs(sum) > 64. * FLT_EPSILON * norm; }

    template <typename Read, typename T>
    struct MeanFreeRhs {
        Read field;
        const T* mean;

        __device__ float load(int3 index) const { return static_cast<float>(T(field.load(index)) - *mean); }
    };

    template <typename View, typename Domain, Location site>
    concept LinearRhs = LinearVector<View, Domain, site, false> || requires(View rhs) {
        requires LinearVector<decltype(rhs.field), Domain, site, false>;
        requires std::same_as<View, MeanFreeRhs<decltype(rhs.field), float>> || std::same_as<View, MeanFreeRhs<decltype(rhs.field), double>>;
    };
}
#endif
