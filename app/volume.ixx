module;
#include "cuda_volume.cuh"
#include <Windows.h>

export module app.volume;

import std;
import vulkan;
import app.device;

export namespace pyro {
    using ::pyro::DomainGeometry;
    using ::pyro::Metrics;
    using ::pyro::Simulation;
    using ::pyro::VectorLayout;
}

export namespace pyro::app {
    struct Volume {
        const vk::Extent3D size;
        Image density;
        vk::raii::Semaphore timeline{nullptr};
        std::uint64_t ready{};
        bool pending{};
        CudaVolume cuda;

        Volume(Device& device, const Simulation& simulation, unsigned field, unsigned channel, bool profile)
            : size{unsigned(simulation.domain.resolution[0]), unsigned(simulation.domain.resolution[1]), unsigned(simulation.domain.resolution[2])},
              density(device, size, vk::Format::eR16Sfloat, vk::ImageUsageFlagBits::eSampled | vk::ImageUsageFlagBits::eStorage, true),
              device(device),
              stream(simulation.stream),
              source(simulation.fields[field]),
              release(device.command()) {
            vk::ExportSemaphoreCreateInfo share{.handleTypes = vk::ExternalSemaphoreHandleTypeFlagBits::eOpaqueWin32};
            const vk::SemaphoreTypeCreateInfo type{.pNext = &share, .semaphoreType = vk::SemaphoreType::eTimeline};
            timeline = device.logical.createSemaphore({.pNext = &type});
            release.begin({.flags = vk::CommandBufferUsageFlagBits::eSimultaneousUse});
            Image::barrier(*release, *density.image, vk::ImageLayout::eUndefined, vk::ImageLayout::eGeneral, vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderSampledRead, {}, {}, device.family, vk::QueueFamilyExternal);
            release.end();
            const std::unique_ptr<void, decltype(&CloseHandle)> memory(device.logical.getMemoryWin32HandleKHR({.memory = *density.memory, .handleType = Image::handle_type}), CloseHandle);
            const std::unique_ptr<void, decltype(&CloseHandle)> semaphore(device.logical.getSemaphoreWin32HandleKHR({.semaphore = *timeline, .handleType = vk::ExternalSemaphoreHandleTypeFlagBits::eOpaqueWin32}), CloseHandle);
            cuda.bind(memory.get(), semaphore.get(), density.bytes, simulation.domain.resolution, source.read(), channel, profile);
        }

        void publish() {
            const vk::CommandBufferSubmitInfo submit{.commandBuffer = *release};
            const vk::SemaphoreSubmitInfo signal{.semaphore = *timeline, .value = ready + 1, .stageMask = vk::PipelineStageFlagBits2::eAllCommands};
            device.queue.submit2(vk::SubmitInfo2{.commandBufferInfoCount = 1, .pCommandBufferInfos = &submit, .signalSemaphoreInfoCount = 1, .pSignalSemaphoreInfos = &signal});
            cuda.publish(stream, source.read(), ready + 1);
            ready += 2;
            pending = true;
        }

        bool acquire(vk::CommandBuffer command) const {
            if (!pending) return false;
            Image::barrier(command, *density.image, vk::ImageLayout::eGeneral, vk::ImageLayout::eGeneral, {}, {}, vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderSampledRead, vk::QueueFamilyExternal, device.family);
            return true;
        }

        void submit(vk::CommandBuffer command, vk::Fence fence, vk::Semaphore acquired, vk::Semaphore finished) {
            const vk::SemaphoreSubmitInfo waits[]{{.semaphore = *timeline, .value = ready, .stageMask = vk::PipelineStageFlagBits2::eAllCommands}, {.semaphore = acquired, .stageMask = vk::PipelineStageFlagBits2::eBlit}};
            const vk::CommandBufferSubmitInfo info{.commandBuffer = command};
            const vk::SemaphoreSubmitInfo signal{.semaphore = finished, .stageMask = vk::PipelineStageFlagBits2::eAllCommands};
            device.queue.submit2(vk::SubmitInfo2{.waitSemaphoreInfoCount = acquired ? 2u : 1u, .pWaitSemaphoreInfos = waits, .commandBufferInfoCount = 1, .pCommandBufferInfos = &info, .signalSemaphoreInfoCount = finished ? 1u : 0u, .pSignalSemaphoreInfos = &signal}, fence);
            pending = false;
        }

    private:
        Device& device;
        cudaStream_t stream;
        const SimulationField& source;
        vk::raii::CommandBuffer release;
    };
}
