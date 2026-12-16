module;
#include <Windows.h>
#include <wincodec.h>
#include <wrl/client.h>

export module app.headless;

import std;
import vulkan;
import app.device;
import app.volume;
import app.renderer;

export namespace pyro::app {
    struct Headless {
        static void run(std::span<wchar_t*> args) {
            const auto grid      = Volume::select(args);
            const unsigned steps = !args.empty() ? std::stoul(args[0]) : grid.default_steps;
            const wchar_t* path  = args.size() > 1 ? args[1] : nullptr;
            Device device(grid.uuid, false);
            Volume volume(device, grid);
            constexpr vk::Extent2D extent{1280, 720};
            Renderer renderer(device, volume, extent);
            volume.run(
                [&](const auto& publish) {
                    volume.publish(publish, steps);
                    constexpr std::uint32_t bytes = extent.width * extent.height * 4;
                    vk::raii::DeviceMemory memory{nullptr};
                    vk::raii::Buffer readback{nullptr};
                    auto command = device.command();
                    command.begin({.flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit});
                    renderer.render(*command, Output::StraightAlpha);
                    if (path) {
                        renderer.prepare_transfer(*command);
                        readback                = device.logical.createBuffer({.size = bytes, .usage = vk::BufferUsageFlagBits::eTransferDst});
                        const auto requirements = readback.getMemoryRequirements();
                        const auto flags        = vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent;
                        memory                  = device.logical.allocateMemory({.allocationSize = requirements.size, .memoryTypeIndex = device.memory_type(requirements.memoryTypeBits, flags)});
                        readback.bindMemory(*memory, 0);
                        const vk::BufferImageCopy copy{.imageSubresource = {.aspectMask = vk::ImageAspectFlagBits::eColor, .layerCount = 1}, .imageExtent = {extent.width, extent.height, 1}};
                        command.copyImageToBuffer(*renderer.color->image, vk::ImageLayout::eTransferSrcOptimal, *readback, copy);
                        const vk::MemoryBarrier2 barrier{.srcStageMask = vk::PipelineStageFlagBits2::eCopy, .srcAccessMask = vk::AccessFlagBits2::eTransferWrite, .dstStageMask = vk::PipelineStageFlagBits2::eHost, .dstAccessMask = vk::AccessFlagBits2::eHostRead};
                        command.pipelineBarrier2(vk::DependencyInfo{.memoryBarrierCount = 1, .pMemoryBarriers = &barrier});
                    }
                    command.end();
                    const vk::SemaphoreSubmitInfo wait{.semaphore = *volume.timeline, .value = volume.ready, .stageMask = vk::PipelineStageFlagBits2::eAllCommands};
                    const vk::CommandBufferSubmitInfo submit{.commandBuffer = *command};
                    auto fence = device.logical.createFence({});
                    device.queue.submit2(vk::SubmitInfo2{.waitSemaphoreInfoCount = 1, .pWaitSemaphoreInfos = &wait, .commandBufferInfoCount = 1, .pCommandBufferInfos = &submit}, *fence);
                    if (device.logical.waitForFences(*fence, true, ~std::uint64_t{}) != vk::Result::eSuccess) throw std::runtime_error("Render fence failed");
                    if (path) save(path, memory, extent, bytes);
                },
                nullptr);
        }

    private:
        static void save(const wchar_t* path, vk::raii::DeviceMemory& memory, vk::Extent2D size, std::uint32_t bytes) {
            const auto check = [](HRESULT result) {
                if (FAILED(result)) throw std::system_error(static_cast<int>(result), std::system_category());
            };
            check(CoInitializeEx(nullptr, COINIT_MULTITHREADED));

            struct Apartment {
                ~Apartment() { CoUninitialize(); }
            } apartment;

            Microsoft::WRL::ComPtr<IWICImagingFactory> factory;
            Microsoft::WRL::ComPtr<IWICStream> stream;
            Microsoft::WRL::ComPtr<IWICBitmapEncoder> encoder;
            Microsoft::WRL::ComPtr<IWICBitmapFrameEncode> frame;
            check(CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&factory)));
            check(factory->CreateStream(&stream));
            check(stream->InitializeFromFilename(path, GENERIC_WRITE));
            check(factory->CreateEncoder(GUID_ContainerFormatPng, nullptr, &encoder));
            check(encoder->Initialize(stream.Get(), WICBitmapEncoderNoCache));
            check(encoder->CreateNewFrame(&frame, nullptr));
            check(frame->Initialize(nullptr));
            check(frame->SetSize(size.width, size.height));
            auto format = GUID_WICPixelFormat32bppBGRA;
            check(frame->SetPixelFormat(&format));
            Microsoft::WRL::ComPtr<IWICBitmap> bitmap;
            auto* pixels      = static_cast<BYTE*>(memory.mapMemory(0, bytes));
            const auto result = factory->CreateBitmapFromMemory(size.width, size.height, GUID_WICPixelFormat32bppRGBA, size.width * 4, bytes, pixels, &bitmap);
            memory.unmapMemory();
            check(result);
            check(frame->WriteSource(bitmap.Get(), nullptr));
            check(frame->Commit());
            check(encoder->Commit());
        }
    };
}
