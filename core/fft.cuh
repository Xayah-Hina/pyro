#ifndef PYRO_CORE_FFT_CUH
#define PYRO_CORE_FFT_CUH
#include <cstddef>
#include <cuda/stream>
#include <cufft.h>

namespace pyro {
    struct RealFFT3D {
        cuda::stream_ref stream;
        cufftComplex* spectrum{};
        std::size_t workspace_offset{};
        std::size_t byte_count{};

        RealFFT3D(int3 resolution, cuda::stream_ref stream);
        ~RealFFT3D();
        RealFFT3D(const RealFFT3D&)            = delete;
        RealFFT3D& operator=(const RealFFT3D&) = delete;
        RealFFT3D(RealFFT3D&& other) noexcept;
        RealFFT3D& operator=(RealFFT3D&& other) noexcept;

        void bind(std::byte* storage);
        void forward(const float* input);
        void inverse(float* output);

    private:
        cufftHandle forward_plan{};
        cufftHandle inverse_plan{};

        static void check(cufftResult result, const char* operation);
        void destroy_plans() noexcept;
    };
}
#endif
