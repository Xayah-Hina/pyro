module;
#include "cuda_volume.cuh"
#include <Windows.h>

export module app.volume;

import std;
import vulkan;
import app.device;

export namespace pyro::app {
    using ::pyro::CudaVolume;

    struct Image {
        static constexpr vk::ImageSubresourceRange range{.aspectMask = vk::ImageAspectFlagBits::eColor, .levelCount = 1, .layerCount = 1};
        static constexpr auto handle_type = vk::ExternalMemoryHandleTypeFlagBits::eOpaqueWin32;
        vk::raii::DeviceMemory memory{nullptr};
        vk::raii::Image image{nullptr};
        vk::raii::ImageView view{nullptr};
        vk::DeviceSize bytes{};

        Image(Device& device, vk::Extent3D extent, vk::Format format, vk::ImageUsageFlags usage, bool external) {
            const vk::ExternalMemoryImageCreateInfo sharing{.handleTypes = handle_type};
            image                   = device.logical.createImage({.pNext = external ? &sharing : nullptr, .imageType = extent.depth > 1 ? vk::ImageType::e3D : vk::ImageType::e2D, .format = format, .extent = extent, .mipLevels = 1, .arrayLayers = 1, .samples = vk::SampleCountFlagBits::e1, .tiling = vk::ImageTiling::eOptimal, .usage = usage});
            const auto requirements = image.getMemoryRequirements();
            bytes                   = requirements.size;
            vk::MemoryDedicatedAllocateInfo dedicated{.image = *image};
            const vk::ExportMemoryAllocateInfo allocation{.pNext = &dedicated, .handleTypes = handle_type};
            memory = device.logical.allocateMemory({.pNext = external ? &allocation : nullptr, .allocationSize = bytes, .memoryTypeIndex = device.memory_type(requirements.memoryTypeBits, vk::MemoryPropertyFlagBits::eDeviceLocal)});
            image.bindMemory(*memory, 0);
            view = device.logical.createImageView({.image = *image, .viewType = extent.depth > 1 ? vk::ImageViewType::e3D : vk::ImageViewType::e2D, .format = format, .subresourceRange = range});
        }

        static void barrier(vk::CommandBuffer command, vk::Image image, vk::ImageLayout from, vk::ImageLayout to, vk::PipelineStageFlags2 before, vk::AccessFlags2 written, vk::PipelineStageFlags2 after, vk::AccessFlags2 needed, std::uint32_t source, std::uint32_t destination) {
            const vk::ImageMemoryBarrier2 change{.srcStageMask = before, .srcAccessMask = written, .dstStageMask = after, .dstAccessMask = needed, .oldLayout = from, .newLayout = to, .srcQueueFamilyIndex = source, .dstQueueFamilyIndex = destination, .image = image, .subresourceRange = range};
            command.pipelineBarrier2(vk::DependencyInfo{.imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &change});
        }
    };

    struct Volume {
        CudaVolume grid;
        Image density;
        vk::raii::Semaphore timeline{nullptr};
        std::uint64_t ready{};

        Volume(Device& device, const CudaVolume& grid)
            : grid(grid),
              density(device, vk::Extent3D{grid.size, grid.size, grid.size}, grid.format == CudaVolume::Format::Density ? vk::Format::eR16Sfloat : vk::Format::eR8G8Unorm, vk::ImageUsageFlagBits::eSampled | vk::ImageUsageFlagBits::eStorage, true),
              device(device),
              release(device.command()) {
            vk::ExportSemaphoreCreateInfo share{.handleTypes = vk::ExternalSemaphoreHandleTypeFlagBits::eOpaqueWin32};
            const vk::SemaphoreTypeCreateInfo type{.pNext = &share, .semaphoreType = vk::SemaphoreType::eTimeline};
            timeline = device.logical.createSemaphore({.pNext = &type});
            release.begin({.flags = vk::CommandBufferUsageFlagBits::eSimultaneousUse});
            Image::barrier(*release, *density.image, vk::ImageLayout::eUndefined, vk::ImageLayout::eGeneral, vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderSampledRead, {}, {}, device.family, vk::QueueFamilyExternal);
            release.end();
        }

        static CudaVolume select(std::span<wchar_t*>& args) {
            auto scene      = CudaVolume::Scene::Plume;
            const auto take = [&](std::wstring_view option) {
                if (args.empty() || option != args.front()) return false;
                args = args.subspan(1);
                return true;
            };
            if (take(L"vortex")) {
                if (take(L"prescribed")) scene = CudaVolume::Scene::Prescribed;
                else if (take(L"unprojected")) scene = CudaVolume::Scene::Unprojected;
                else {
                    take(L"free");
                    scene = CudaVolume::Scene::Free;
                }
            } else take(L"plume");
            unsigned size = 256;
            if (!args.empty()) {
                size = std::stoul(args.front());
                args = args.subspan(1);
            }
            return CudaVolume::describe(scene, size);
        }

        void run(const CudaVolume::Loop& loop, CudaVolume::Metrics* metrics) const {
            const std::unique_ptr<void, decltype(&CloseHandle)> memory(device.logical.getMemoryWin32HandleKHR({.memory = *density.memory, .handleType = Image::handle_type}), CloseHandle);
            const std::unique_ptr<void, decltype(&CloseHandle)> semaphore(device.logical.getSemaphoreWin32HandleKHR({.semaphore = *timeline, .handleType = vk::ExternalSemaphoreHandleTypeFlagBits::eOpaqueWin32}), CloseHandle);
            grid.run({memory.get(), semaphore.get(), density.bytes}, loop, metrics);
        }

        void publish(const CudaVolume::Publish& publish, unsigned steps) {
            const vk::CommandBufferSubmitInfo submit{.commandBuffer = *release};
            const vk::SemaphoreSubmitInfo signal{.semaphore = *timeline, .value = ready + 1, .stageMask = vk::PipelineStageFlagBits2::eAllCommands};
            device.queue.submit2(vk::SubmitInfo2{.commandBufferInfoCount = 1, .pCommandBufferInfos = &submit, .signalSemaphoreInfoCount = 1, .pSignalSemaphoreInfos = &signal});
            publish(steps, ready + 1);
            ready += 2;
        }

    private:
        Device& device;
        vk::raii::CommandBuffer release;
    };
}
