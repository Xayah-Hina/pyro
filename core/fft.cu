#include "fft.cuh"
#include <algorithm>
#include <cstddef>
#include <cuda/stream>
#include <stdexcept>
#include <string>
#include <utility>

namespace pyro {
    RealFFT3D::RealFFT3D(int3 resolution, cuda::stream_ref stream)
        : stream(stream) {
        try {
            const auto make_plan = [&](cufftHandle& plan, cufftType type) {
                std::size_t bytes{};
                check(cufftCreate(&plan), "cufftCreate");
                check(cufftSetAutoAllocation(plan, 0), "cufftSetAutoAllocation");
                check(cufftMakePlan3d(plan, resolution.z, resolution.y, resolution.x, type, &bytes), "cufftMakePlan3d");
                check(cufftSetStream(plan, stream.get()), "cufftSetStream");
                check(cufftGetSize(plan, &bytes), "cufftGetSize");
                return bytes;
            };
            const auto forward_bytes = make_plan(forward_plan, CUFFT_R2C);
            const auto inverse_bytes = make_plan(inverse_plan, CUFFT_C2R);
            const auto bytes         = std::max(forward_bytes, inverse_bytes);
            const auto count         = static_cast<std::size_t>(resolution.x / 2 + 1) * resolution.y * resolution.z;
            workspace_offset         = (count * sizeof(cufftComplex) + 255) / 256 * 256;
            byte_count               = workspace_offset + bytes;
        } catch (...) {
            destroy_plans();
            throw;
        }
    }

    RealFFT3D::~RealFFT3D() { destroy_plans(); }

    RealFFT3D::RealFFT3D(RealFFT3D&& other) noexcept
        : stream(other.stream),
          spectrum(std::exchange(other.spectrum, nullptr)),
          workspace_offset(other.workspace_offset),
          byte_count(other.byte_count),
          forward_plan(std::exchange(other.forward_plan, 0)),
          inverse_plan(std::exchange(other.inverse_plan, 0)) {}

    RealFFT3D& RealFFT3D::operator=(RealFFT3D&& other) noexcept {
        RealFFT3D replacement(std::move(other));
        std::swap(stream, replacement.stream);
        std::swap(spectrum, replacement.spectrum);
        std::swap(workspace_offset, replacement.workspace_offset);
        std::swap(byte_count, replacement.byte_count);
        std::swap(forward_plan, replacement.forward_plan);
        std::swap(inverse_plan, replacement.inverse_plan);
        return *this;
    }

    void RealFFT3D::bind(std::byte* storage) {
        spectrum = reinterpret_cast<cufftComplex*>(storage);
        if (byte_count == workspace_offset) return;
        check(cufftSetWorkArea(forward_plan, storage + workspace_offset), "cufftSetWorkArea");
        check(cufftSetWorkArea(inverse_plan, storage + workspace_offset), "cufftSetWorkArea");
    }

    void RealFFT3D::forward(const float* input) { check(cufftExecR2C(forward_plan, const_cast<float*>(input), spectrum), "cufftExecR2C"); }

    void RealFFT3D::inverse(float* output) { check(cufftExecC2R(inverse_plan, spectrum, output), "cufftExecC2R"); }

    void RealFFT3D::check(cufftResult result, const char* operation) {
        if (result != CUFFT_SUCCESS) throw std::runtime_error(std::string(operation) + " failed with cuFFT error " + std::to_string(result));
    }

    void RealFFT3D::destroy_plans() noexcept {
        if (inverse_plan) cufftDestroy(inverse_plan);
        if (forward_plan) cufftDestroy(forward_plan);
    }
}
