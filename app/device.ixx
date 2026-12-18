module;
#include <Windows.h>
#include <cuda/devices>
#include <cuda_runtime_api.h>

export module app.device;

import std;
import vulkan;

export namespace pyro::app {
    struct Device {
        vk::raii::Context context;
        vk::raii::Instance instance{nullptr};
        vk::raii::PhysicalDevice physical{nullptr};
        vk::raii::Device logical{nullptr};
        vk::raii::Queue queue{nullptr};
        vk::raii::CommandPool pool{nullptr};
        std::uint32_t family{};

        Device(cuda::device_ref cuda_device, bool windowed) {
            cudaDeviceProp properties{};
            if (const auto status = cudaGetDeviceProperties(&properties, cuda_device.get()); status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
            const auto uuid = std::bit_cast<std::array<unsigned char, 16>>(properties.uuid);

            std::wstring path(32768, L'\0');
            const auto length = GetModuleFileNameW(nullptr, path.data(), static_cast<DWORD>(path.size()));
            if (!length) throw std::system_error(GetLastError(), std::system_category());
            path.resize(length);
            shader_directory = std::filesystem::path(path).parent_path();

            const vk::ApplicationInfo info{.pApplicationName = "Pyro", .apiVersion = vk::ApiVersion14};
            const char* surfaces[]{"VK_KHR_surface", "VK_KHR_win32_surface"};
            instance = vk::raii::Instance(context, vk::InstanceCreateInfo{.pApplicationInfo = &info, .enabledExtensionCount = windowed ? 2u : 0u, .ppEnabledExtensionNames = surfaces});
            for (auto& gpu : instance.enumeratePhysicalDevices()) {
                const auto props = gpu.getProperties2<vk::PhysicalDeviceProperties2, vk::PhysicalDeviceIDProperties>();
                if (std::ranges::equal(props.get<vk::PhysicalDeviceIDProperties>().deviceUUID, uuid)) {
                    physical = std::move(gpu);
                    break;
                }
            }
            if (!*physical) throw std::runtime_error("No Vulkan device matches the CUDA UUID");
            const auto families = physical.getQueueFamilyProperties();
            const auto flags    = vk::QueueFlagBits::eCompute | vk::QueueFlagBits::eGraphics;
            const auto selected = std::ranges::find_if(families, [&](const auto& q) { return (q.queueFlags & flags) == flags; });
            if (selected == families.end()) throw std::runtime_error("No graphics and compute queue");
            family = static_cast<std::uint32_t>(selected - families.begin());

            const float priority = 1.f;
            const vk::DeviceQueueCreateInfo queue_info{.queueFamilyIndex = family, .queueCount = 1, .pQueuePriorities = &priority};
            const char* extensions[]{"VK_KHR_external_memory_win32", "VK_KHR_external_semaphore_win32", "VK_KHR_swapchain"};
            vk::PhysicalDeviceVulkan13Features v13{.synchronization2 = true, .maintenance4 = true};
            vk::PhysicalDeviceVulkan12Features v12{.pNext = &v13, .timelineSemaphore = true};
            const vk::PhysicalDeviceFeatures features{.shaderStorageImageExtendedFormats = true};
            logical = vk::raii::Device(physical, vk::DeviceCreateInfo{.pNext = &v12, .queueCreateInfoCount = 1, .pQueueCreateInfos = &queue_info, .enabledExtensionCount = windowed ? 3u : 2u, .ppEnabledExtensionNames = extensions, .pEnabledFeatures = &features});
            queue   = logical.getQueue(family, 0);
            pool    = vk::raii::CommandPool(logical, vk::CommandPoolCreateInfo{.flags = vk::CommandPoolCreateFlagBits::eResetCommandBuffer, .queueFamilyIndex = family});
        }

        std::uint32_t memory_type(std::uint32_t mask, vk::MemoryPropertyFlags flags) const {
            const auto props = physical.getMemoryProperties();
            for (std::uint32_t i = 0; i < props.memoryTypeCount; ++i) {
                const auto properties = props.memoryTypes[i].propertyFlags;
                if ((mask & (1u << i)) && (properties & flags) == flags) return i;
            }
            throw std::runtime_error("No matching Vulkan memory type");
        }

        vk::raii::Pipeline pipeline(vk::PipelineLayout layout, const char* name) const {
            std::ifstream file;
            file.exceptions(std::ios::failbit | std::ios::badbit);
            file.open(shader_directory / name, std::ios::binary | std::ios::ate);
            const auto bytes = static_cast<std::size_t>(file.tellg());
            std::vector<std::uint32_t> words(bytes / sizeof(std::uint32_t));
            file.seekg(0);
            file.read(reinterpret_cast<char*>(words.data()), bytes);
            auto shader = logical.createShaderModule({.codeSize = bytes, .pCode = words.data()});
            return logical.createComputePipeline(nullptr, {.stage = {.stage = vk::ShaderStageFlagBits::eCompute, .module = *shader, .pName = "main"}, .layout = layout});
        }

        vk::raii::CommandBuffer command() const {
            auto list = logical.allocateCommandBuffers({.commandPool = *pool, .level = vk::CommandBufferLevel::ePrimary, .commandBufferCount = 1});
            return std::move(list.front());
        }

    private:
        std::filesystem::path shader_directory;
    };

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
}
