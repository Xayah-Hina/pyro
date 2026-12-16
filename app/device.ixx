module;
#include <Windows.h>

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

        Device(const std::array<unsigned char, 16>& uuid, bool windowed) {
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
            std::wstring path(32768, L'\0');
            const auto length = GetModuleFileNameW(nullptr, path.data(), static_cast<DWORD>(path.size()));
            if (!length) throw std::system_error(GetLastError(), std::system_category());
            path.resize(length);
            const auto directory = std::filesystem::path(path).parent_path();
            std::ifstream file;
            file.exceptions(std::ios::failbit | std::ios::badbit);
            file.open(directory / name, std::ios::binary | std::ios::ate);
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
    };
}
