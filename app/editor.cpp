#include <Windows.h>
#include <dwmapi.h>

import std;
import vulkan;
import pyro.scene;
import app.device;
import app.volume;
import app.renderer;
import app.hud;

namespace pyro::app {
    struct Editor {
        Editor(Simulation& simulation, const usd::ViewConfig& settings)
            : simulation(simulation),
              settings(settings),
              camera(settings.camera) {
            SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
            const WNDCLASSW type{.lpfnWndProc = events, .hInstance = GetModuleHandleW(nullptr), .hCursor = LoadCursorW(nullptr, IDC_ARROW), .hbrBackground = static_cast<HBRUSH>(GetStockObject(BLACK_BRUSH)), .lpszClassName = L"PyroEditor"};
            if (!RegisterClassW(&type)) throw std::system_error(GetLastError(), std::system_category());
            RECT work{};
            SystemParametersInfoW(SPI_GETWORKAREA, 0, &work, 0);
            const int x = work.left + (work.right - work.left - int(initial_size.width)) / 2;
            const int y = work.top + (work.bottom - work.top - int(initial_size.height)) / 2;
            window      = CreateWindowExW(WS_EX_APPWINDOW, type.lpszClassName, L"Pyro", WS_POPUP | WS_THICKFRAME, x, y, initial_size.width, initial_size.height, nullptr, nullptr, type.hInstance, this);
            if (!window) throw std::system_error(GetLastError(), std::system_category());
            const DWM_WINDOW_CORNER_PREFERENCE corners = DWMWCP_DONOTROUND;
            const COLORREF border                      = DWMWA_COLOR_NONE;
            DwmSetWindowAttribute(window, DWMWA_WINDOW_CORNER_PREFERENCE, &corners, sizeof(corners));
            DwmSetWindowAttribute(window, DWMWA_BORDER_COLOR, &border, sizeof(border));
            ShowWindow(window, SW_SHOWNORMAL);
        }

        Editor(const Editor&)            = delete;
        Editor& operator=(const Editor&) = delete;

        ~Editor() { DestroyWindow(window); }

        void run() {
            Device device(simulation.uuid, true);
            auto surface = device.instance.createWin32SurfaceKHR({.hinstance = GetModuleHandleW(nullptr), .hwnd = window});
            if (!device.physical.getSurfaceSupportKHR(device.family, *surface)) throw std::runtime_error("Queue cannot present");

            Volume volume(device, simulation, settings.field, true);
            Renderer renderer(device, volume, simulation.domain, initial_size);
            Hud hud(device, simulation, settings.title);
            hud.bind(*renderer.color->view);

            vk::raii::SwapchainKHR chain{nullptr};
            std::vector<vk::Image> images;
            std::vector<vk::raii::Semaphore> finished;
            auto acquired = device.logical.createSemaphore({});
            auto fence    = device.logical.createFence({.flags = vk::FenceCreateFlagBits::eSignaled});
            auto command  = device.command();

            try {
                while (running) {
                    MSG message;
                    while (PeekMessageW(&message, nullptr, 0, 0, PM_REMOVE)) {
                        TranslateMessage(&message);
                        DispatchMessageW(&message);
                    }
                    if (!running) break;
                    if (minimized || (paused && !redraw && !resized)) {
                        WaitMessage();
                        continue;
                    }

                    if (resized || !*chain) {
                        device.queue.waitIdle();
                        const auto caps   = device.physical.getSurfaceCapabilitiesKHR(*surface);
                        const auto extent = caps.currentExtent;
                        if (!extent.width || !extent.height) {
                            minimized = true;
                            continue;
                        }
                        auto count = caps.minImageCount + 1;
                        if (caps.maxImageCount) count = std::min(count, caps.maxImageCount);
                        chain  = device.logical.createSwapchainKHR({.surface = *surface, .minImageCount = count, .imageFormat = vk::Format::eB8G8R8A8Unorm, .imageColorSpace = vk::ColorSpaceKHR::eSrgbNonlinear, .imageExtent = extent, .imageArrayLayers = 1, .imageUsage = vk::ImageUsageFlagBits::eTransferDst, .preTransform = caps.currentTransform, .compositeAlpha = vk::CompositeAlphaFlagBitsKHR::eOpaque, .presentMode = vk::PresentModeKHR::eFifo, .clipped = true, .oldSwapchain = *chain});
                        images = chain.getImages();
                        finished.clear();
                        for (std::size_t i = 0; i < images.size(); ++i) finished.push_back(device.logical.createSemaphore({}));
                        if (extent != renderer.size) {
                            renderer.resize(extent);
                            hud.bind(*renderer.color->view);
                        }
                        restart = true;
                        resized = false;
                    }

                    const bool publish = (!paused || !volume.ready) && volume.submitted == volume.ready;
                    if (publish) {
                        simulation.advance(paused ? 0u : 1u);
                        volume.publish();
                    }
                    const auto completed = device.logical.waitForFences(*fence, true, ~std::uint64_t{});
                    if (completed != vk::Result::eSuccess) throw std::runtime_error("Render fence failed");
                    hud.collect(std::exchange(restart, false));

                    try {
                        const auto [result, index] = chain.acquireNextImage(~std::uint64_t{}, *acquired);
                        if (result == vk::Result::eSuboptimalKHR) resized = true;
                        command.reset();
                        command.begin({.flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit});
                        hud.prepare(*command, GetDpiForWindow(window), simulation.metrics, paused);
                        const auto margin = static_cast<LONG>(hud.geometry.margin);
                        drag              = {margin, margin, margin + static_cast<LONG>(hud.extent.width), margin + static_cast<LONG>(hud.extent.height)};

                        if (!paused) {
                            command.resetQueryPool(*hud.queries, 0, 2);
                            command.writeTimestamp2(vk::PipelineStageFlagBits2::eTopOfPipe, *hud.queries, 0);
                        }
                        renderer.render(*command, camera, Output::OpaqueBlack);
                        const vk::MemoryBarrier2 ready{.srcStageMask = vk::PipelineStageFlagBits2::eComputeShader, .srcAccessMask = vk::AccessFlagBits2::eShaderStorageWrite, .dstStageMask = vk::PipelineStageFlagBits2::eAllCommands, .dstAccessMask = vk::AccessFlagBits2::eMemoryRead | vk::AccessFlagBits2::eShaderStorageWrite};
                        command.pipelineBarrier2(vk::DependencyInfo{.memoryBarrierCount = 1, .pMemoryBarriers = &ready});
                        if (!paused) command.writeTimestamp2(vk::PipelineStageFlagBits2::eBottomOfPipe, *hud.queries, 1);
                        hud.draw(*command);

                        renderer.prepare_transfer(*command);
                        constexpr auto blit   = vk::PipelineStageFlagBits2::eBlit;
                        constexpr auto write  = vk::AccessFlagBits2::eTransferWrite;
                        constexpr auto target = vk::ImageLayout::eTransferDstOptimal;
                        Image::barrier(*command, images[index], vk::ImageLayout::eUndefined, target, blit, {}, blit, write, vk::QueueFamilyIgnored, vk::QueueFamilyIgnored);
                        constexpr vk::ImageSubresourceLayers layer{.aspectMask = vk::ImageAspectFlagBits::eColor, .layerCount = 1};
                        const vk::Offset3D end{static_cast<int>(renderer.size.width), static_cast<int>(renderer.size.height), 1};
                        vk::ImageBlit region{.srcSubresource = layer, .dstSubresource = layer};
                        region.srcOffsets[1] = region.dstOffsets[1] = end;
                        command.blitImage(*renderer.color->image, vk::ImageLayout::eTransferSrcOptimal, images[index], target, region, vk::Filter::eNearest);
                        Image::barrier(*command, images[index], target, vk::ImageLayout::ePresentSrcKHR, blit, write, {}, {}, vk::QueueFamilyIgnored, vk::QueueFamilyIgnored);
                        command.end();

                        const vk::SemaphoreSubmitInfo waits[]{{.semaphore = *volume.timeline, .value = volume.ready, .stageMask = vk::PipelineStageFlagBits2::eAllCommands}, {.semaphore = *acquired, .stageMask = blit}};
                        const vk::CommandBufferSubmitInfo submit{.commandBuffer = *command};
                        const vk::SemaphoreSubmitInfo signal{.semaphore = *finished[index], .stageMask = vk::PipelineStageFlagBits2::eAllCommands};
                        if (publish) simulation.check();
                        device.logical.resetFences(*fence);
                        device.queue.submit2(vk::SubmitInfo2{.waitSemaphoreInfoCount = std::size(waits), .pWaitSemaphoreInfos = waits, .commandBufferInfoCount = 1, .pCommandBufferInfos = &submit, .signalSemaphoreInfoCount = 1, .pSignalSemaphoreInfos = &signal}, *fence);
                        const bool updated = volume.submitted != volume.ready;
                        volume.submitted   = volume.ready;
                        if (updated) simulation.collect();
                        const auto presented = device.queue.presentKHR({.waitSemaphoreCount = 1, .pWaitSemaphores = &*finished[index], .swapchainCount = 1, .pSwapchains = &*chain, .pImageIndices = &index});
                        if (presented == vk::Result::eSuboptimalKHR) resized = true;
                        if (!paused) hud.presented(simulation.metrics, volume.cuda.elapsed());
                        redraw = false;
                    } catch (const vk::OutOfDateKHRError&) {
                        if (publish && volume.submitted != volume.ready) simulation.check();
                        resized = true;
                    }
                }
            } catch (...) {
                device.queue.waitIdle();
                throw;
            }
            device.queue.waitIdle();
        }

    private:
        static constexpr vk::Extent2D initial_size{1280, 720};
        Simulation& simulation;
        const usd::ViewConfig& settings;
        usd::Camera camera;
        HWND window{};
        POINT mouse{};
        RECT drag{};
        bool restart = true;
        bool running = true;
        bool paused{}, minimized{}, resized{}, redraw = true;

        static LRESULT CALLBACK events(HWND window, UINT message, WPARAM key, LPARAM data) {
            if (message == WM_NCCREATE) {
                const auto info = reinterpret_cast<const CREATESTRUCTW*>(data);
                SetWindowLongPtrW(window, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(info->lpCreateParams));
            }
            auto* self = reinterpret_cast<Editor*>(GetWindowLongPtrW(window, GWLP_USERDATA));
            if (!self) return DefWindowProcW(window, message, key, data);

            switch (message) {
            case WM_NCCALCSIZE:
            case WM_CLOSE:
            case WM_NCLBUTTONDBLCLK: return 0;
            case WM_NCHITTEST:
                {
                    POINT p{static_cast<short>(LOWORD(data)), static_cast<short>(HIWORD(data))};
                    ScreenToClient(window, &p);
                    RECT area{};
                    GetClientRect(window, &area);
                    const int edge  = MulDiv(6, GetDpiForWindow(window), 96);
                    const bool left = p.x < edge, right = p.x >= area.right - edge;
                    if (p.y < edge) return left ? HTTOPLEFT : right ? HTTOPRIGHT : HTTOP;
                    if (p.y >= area.bottom - edge) return left ? HTBOTTOMLEFT : right ? HTBOTTOMRIGHT : HTBOTTOM;
                    if (left) return HTLEFT;
                    if (right) return HTRIGHT;
                    return PtInRect(&self->drag, p) ? HTCAPTION : HTCLIENT;
                }
            case WM_DPICHANGED:
                {
                    const auto& rect = *reinterpret_cast<const RECT*>(data);
                    SetWindowPos(window, nullptr, rect.left, rect.top, rect.right - rect.left, rect.bottom - rect.top, SWP_NOACTIVATE | SWP_NOZORDER);
                    self->redraw = true;
                    return 0;
                }
            case WM_EXITSIZEMOVE: self->restart = true; return 0;
            case WM_SIZE:
                self->minimized = key == SIZE_MINIMIZED || !LOWORD(data) || !HIWORD(data);
                self->resized   = true;
                return 0;
            case WM_PAINT:
                {
                    PAINTSTRUCT paint;
                    BeginPaint(window, &paint);
                    EndPaint(window, &paint);
                    self->redraw = true;
                    return 0;
                }
            case WM_LBUTTONDOWN:
                self->mouse = {static_cast<short>(LOWORD(data)), static_cast<short>(HIWORD(data))};
                SetCapture(window);
                return 0;
            case WM_LBUTTONUP: ReleaseCapture(); return 0;
            case WM_MOUSEMOVE:
                if (GetCapture() == window) {
                    const POINT p{static_cast<short>(LOWORD(data)), static_cast<short>(HIWORD(data))};
                    self->camera.azimuth -= .008f * (p.x - self->mouse.x);
                    self->camera.elevation = std::clamp(self->camera.elevation + .008f * (p.y - self->mouse.y), -1.56f, 1.56f);
                    self->mouse            = p;
                    self->redraw           = true;
                }
                return 0;
            case WM_MOUSEWHEEL:
                self->camera.distance = std::clamp(self->camera.distance * std::exp(-.12f * GET_WHEEL_DELTA_WPARAM(key) / WHEEL_DELTA), .15f, 8.f);
                self->redraw          = true;
                return 0;
            case WM_KEYDOWN:
                if (data & (1LL << 30)) return 0;
                if (key == 'W' && (GetKeyState(VK_CONTROL) & 0x8000)) self->running = false;
                if (key == VK_SPACE) {
                    self->paused  = !self->paused;
                    self->restart = true;
                    self->redraw  = true;
                }
                return 0;
            }
            return DefWindowProcW(window, message, key, data);
        }
    };
}

int wmain(int argc, wchar_t** argv) try {
    if (argc != 2) throw std::runtime_error("Usage: editor scene.usda");
    const auto scene = pyro::usd::Scene::read(argv[1]);
    pyro::Simulation::run(scene.simulation, true, [&](auto& simulation) { pyro::app::Editor{simulation, scene.view}.run(); });
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
