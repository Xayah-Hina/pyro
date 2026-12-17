module;
#include "cuda_volume.cuh"
#include <Windows.h>

export module app.volume;

import std;
import vulkan;
import app.device;

export namespace pyro::app {
    struct Volume {
        const unsigned size;
        Image density;
        vk::raii::Semaphore timeline{nullptr};
        std::uint64_t ready{}, submitted{};
        CudaVolume cuda;

        Volume(Device& device, unsigned resolution, bool profile)
            : size(resolution),
              density(device, vk::Extent3D{size, size, size}, vk::Format::eR16Sfloat, vk::ImageUsageFlagBits::eSampled | vk::ImageUsageFlagBits::eStorage, true),
              device(device),
              release(device.command()) {
            vk::ExportSemaphoreCreateInfo share{.handleTypes = vk::ExternalSemaphoreHandleTypeFlagBits::eOpaqueWin32};
            const vk::SemaphoreTypeCreateInfo type{.pNext = &share, .semaphoreType = vk::SemaphoreType::eTimeline};
            timeline = device.logical.createSemaphore({.pNext = &type});
            release.begin({.flags = vk::CommandBufferUsageFlagBits::eSimultaneousUse});
            Image::barrier(*release, *density.image, vk::ImageLayout::eUndefined, vk::ImageLayout::eGeneral, vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderSampledRead, {}, {}, device.family, vk::QueueFamilyExternal);
            release.end();
            const std::unique_ptr<void, decltype(&CloseHandle)> memory(device.logical.getMemoryWin32HandleKHR({.memory = *density.memory, .handleType = Image::handle_type}), CloseHandle);
            const std::unique_ptr<void, decltype(&CloseHandle)> semaphore(device.logical.getSemaphoreWin32HandleKHR({.semaphore = *timeline, .handleType = vk::ExternalSemaphoreHandleTypeFlagBits::eOpaqueWin32}), CloseHandle);
            cuda.bind(memory.get(), semaphore.get(), density.bytes, size, profile);
        }

        void publish(cudaStream_t stream, const float* field) {
            const vk::CommandBufferSubmitInfo submit{.commandBuffer = *release};
            const vk::SemaphoreSubmitInfo signal{.semaphore = *timeline, .value = ready + 1, .stageMask = vk::PipelineStageFlagBits2::eAllCommands};
            device.queue.submit2(vk::SubmitInfo2{.commandBufferInfoCount = 1, .pCommandBufferInfos = &submit, .signalSemaphoreInfoCount = 1, .pSignalSemaphoreInfos = &signal});
            cuda.publish(stream, field, ready + 1);
            ready += 2;
        }

        bool acquire(vk::CommandBuffer command) const {
            if (ready == submitted) return false;
            Image::barrier(command, *density.image, vk::ImageLayout::eGeneral, vk::ImageLayout::eGeneral, {}, {}, vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderSampledRead, vk::QueueFamilyExternal, device.family);
            return true;
        }

    private:
        Device& device;
        vk::raii::CommandBuffer release;
    };
}
