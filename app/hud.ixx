module;
#include <Windows.h>
#include <dwrite.h>
#include <wrl/client.h>

export module app.hud;

import std;
import vulkan;
import app.device;
import app.volume;

export namespace pyro::app {
    struct Hud {
        struct Layout {
            unsigned margin, gap, width, height, title_width, title_height, stride, simulation, transfer;
        };

        using Metrics = CudaVolume::Metrics;

        vk::raii::QueryPool queries;
        Layout geometry{};
        vk::Extent2D extent{};

        explicit Hud(Device& device)
            : queries(device.logical, vk::QueryPoolCreateInfo{.queryType = vk::QueryType::eTimestamp, .queryCount = 2}),
              device(device),
              tick_ms(device.physical.getProperties().limits.timestampPeriod * 1.e-6) {
            constexpr auto stage = vk::ShaderStageFlagBits::eCompute;
            constexpr vk::DescriptorSetLayoutBinding bindings[]{{0, vk::DescriptorType::eSampledImage, 1, stage}, {1, vk::DescriptorType::eStorageBuffer, 1, stage}, {2, vk::DescriptorType::eStorageImage, 1, stage}};
            layout = device.logical.createDescriptorSetLayout({.bindingCount = std::size(bindings), .pBindings = bindings});
            constexpr vk::DescriptorPoolSize sizes[]{{vk::DescriptorType::eSampledImage, 1}, {vk::DescriptorType::eStorageBuffer, 1}, {vk::DescriptorType::eStorageImage, 1}};
            pool        = device.logical.createDescriptorPool({.flags = vk::DescriptorPoolCreateFlagBits::eFreeDescriptorSet, .maxSets = 1, .poolSizeCount = std::size(sizes), .pPoolSizes = sizes});
            descriptors = std::move(device.logical.allocateDescriptorSets({.descriptorPool = *pool, .descriptorSetCount = 1, .pSetLayouts = &*layout}).front());
            constexpr vk::PushConstantRange range{stage, 0, sizeof(Layout)};
            pipeline_layout = device.logical.createPipelineLayout({.setLayoutCount = 1, .pSetLayouts = &*layout, .pushConstantRangeCount = 1, .pPushConstantRanges = &range});
            pipeline        = device.pipeline(*pipeline_layout, "hud.spv");
        }

        void bind(vk::ImageView color) const {
            const vk::DescriptorImageInfo output{.imageView = color, .imageLayout = vk::ImageLayout::eGeneral};
            device.logical.updateDescriptorSets(vk::WriteDescriptorSet{.dstSet = *descriptors, .dstBinding = 2, .descriptorCount = 1, .descriptorType = vk::DescriptorType::eStorageImage, .pImageInfo = &output}, {});
        }

        void presented(const Metrics& frame) {
            pending      = true;
            previous     = frame;
            presented_at = std::chrono::steady_clock::now();
        }

        void collect(bool restart) {
            if (pending) {
                pending = false;
                std::uint64_t ticks[2];
                const auto result = queries.getResults(0, 2, sizeof(ticks), ticks, sizeof(ticks[0]), vk::QueryResultFlagBits::e64);
                if (result != vk::Result::eSuccess) throw std::runtime_error("Render timestamps unavailable");
                if (start == std::chrono::steady_clock::time_point{}) start = presented_at;
                else {
                    const double elapsed = std::chrono::duration<double, std::milli>(presented_at - start).count();
                    for (unsigned i = 0; i < Metrics::Count; ++i) sum[i] += previous.ms[i];
                    sum.back() += (ticks[1] - ticks[0]) * tick_ms;
                    ++samples;
                    if (elapsed >= 250. || !frame_ms || restart) {
                        frame_ms = elapsed / samples;
                        for (unsigned i = 0; i < mean.size(); ++i) mean[i] = sum[i] / samples;
                        samples = 0;
                        sum.fill(0.);
                        start = presented_at;
                        dirty = true;
                    }
                }
            }
            if (restart) {
                start = {};
                sum.fill(0.);
                samples = 0;
                dirty   = true;
            }
        }

        void prepare(vk::CommandBuffer command, unsigned window_dpi, const CudaVolume& grid, const Metrics& frame, bool paused) {
            if (dpi != window_dpi) {
                dpi = window_dpi;
                build_atlas(command);
                dirty = true;
            }
            if (!dirty && (grid.format == CudaVolume::Format::Density || paused)) return;
            dirty = false;
            Lines lines{};
            const auto write = [&](unsigned row, std::string_view text) { std::ranges::copy(text.substr(0, stride), lines[row].begin()); };
            if (paused) write(0, "PAUSED");
            else if (frame_ms) write(0, std::format("{:.1f} FPS   {:.2f} ms", 1000. / frame_ms, frame_ms));
            else write(0, "-- FPS   -- ms");
            write(1, std::format("{}\x7f MAC   Step {}   {:.3f} s", grid.size, frame.step, frame.time));
            unsigned row      = 2;
            const bool vortex = grid.format != CudaVolume::Format::Density;
            if (vortex) {
                const auto mode = grid.scene == CudaVolume::Scene::Free ? "Free" : grid.scene == CudaVolume::Scene::Prescribed ? "Prescribed" : "Unprojected";
                write(row++, std::format("Vortex / {}", mode));
                write(row++, "Red: numerical   Cyan: exact");
            }
            geometry.simulation = row;
            constexpr std::string_view labels[]{"Simulation", "  Velocity", "  Forces", "  Pressure", "  Projection", "  Smoke", "  Temperature", "  Sources", "Transfer", "Rendering"};
            for (unsigned i = 0; i < mean.size(); ++i) {
                if (vortex && (i == Metrics::Forces || i == Metrics::Temperature || i == Metrics::Sources)) continue;
                if (grid.scene == CudaVolume::Scene::Prescribed && i == Metrics::Velocity) continue;
                if (vortex && grid.scene != CudaVolume::Scene::Free && (i == Metrics::Pressure || i == Metrics::Projection)) continue;
                if (i == Metrics::Transfer) geometry.transfer = row;
                const auto label = vortex && i == Metrics::Density ? "  Tracer" : labels[i];
                const auto unit  = i == 0 || i >= Metrics::Transfer ? " ms" : "";
                if (frame_ms) write(row++, std::format("{:<16}{:>7.2f}{}", label, mean[i], unit));
                else write(row++, std::format("{:<16}{:>7}{}", label, "--", unit));
            }
            unsigned width{};
            for (unsigned i = 0; i < lines.size(); ++i) {
                const auto length = static_cast<unsigned>(std::ranges::find(lines[i], '\0') - lines[i].begin());
                width             = std::max(width, length * (i ? geometry.width : geometry.title_width));
            }
            extent = {width, geometry.title_height + (row - 1) * geometry.height + 2 * geometry.gap};
            std::memcpy(memory.mapMemory(0, sizeof(lines)), &lines, sizeof(lines));
            memory.unmapMemory();
        }

        void draw(vk::CommandBuffer command) const {
            command.bindPipeline(vk::PipelineBindPoint::eCompute, *pipeline);
            command.bindDescriptorSets(vk::PipelineBindPoint::eCompute, *pipeline_layout, 0, *descriptors, {});
            command.pushConstants(*pipeline_layout, vk::ShaderStageFlagBits::eCompute, 0, sizeof(geometry), &geometry);
            command.dispatch((extent.width + 7) / 8, (extent.height + 7) / 8, 1);
        }

    private:
        static constexpr unsigned stride = 40;
        using Lines                      = std::array<std::array<char, stride>, 12>;

        Device& device;
        const double tick_ms;
        vk::raii::DescriptorSetLayout layout{nullptr};
        vk::raii::DescriptorPool pool{nullptr};
        vk::raii::DescriptorSet descriptors{nullptr};
        vk::raii::PipelineLayout pipeline_layout{nullptr};
        vk::raii::Pipeline pipeline{nullptr};
        std::optional<Image> atlas;
        vk::raii::DeviceMemory memory{nullptr};
        vk::raii::Buffer buffer{nullptr};
        unsigned dpi{};
        bool pending{}, dirty = true;
        Metrics previous{};
        std::chrono::steady_clock::time_point start{}, presented_at{};
        std::array<double, Metrics::Count + 1> sum{}, mean{};
        unsigned samples{};
        double frame_ms{};

        void build_atlas(vk::CommandBuffer command) {
            const auto check = [](HRESULT hr) {
                if (FAILED(hr)) throw std::system_error(static_cast<int>(hr), std::system_category());
            };

            Microsoft::WRL::ComPtr<IDWriteFactory> factory;
            Microsoft::WRL::ComPtr<IDWriteFontCollection> collection;
            Microsoft::WRL::ComPtr<IDWriteFontFamily> family;
            Microsoft::WRL::ComPtr<IDWriteFont> font;
            Microsoft::WRL::ComPtr<IDWriteFontFace> face;
            check(DWriteCreateFactory(DWRITE_FACTORY_TYPE_SHARED, __uuidof(IDWriteFactory), reinterpret_cast<IUnknown**>(factory.GetAddressOf())));
            check(factory->GetSystemFontCollection(&collection));
            UINT32 index{};
            BOOL exists{};
            check(collection->FindFamilyName(L"Consolas", &index, &exists));
            if (!exists) throw std::runtime_error("Consolas is required");
            check(collection->GetFontFamily(index, &family));
            check(family->GetFirstMatchingFont(DWRITE_FONT_WEIGHT_NORMAL, DWRITE_FONT_STRETCH_NORMAL, DWRITE_FONT_STYLE_NORMAL, &font));
            check(font->CreateFontFace(&face));

            DWRITE_FONT_METRICS metrics{};
            face->GetMetrics(&metrics);
            std::array<UINT32, 96> codes{};
            std::iota(codes.begin(), codes.end(), 32u);
            codes.back() = 0xb3;
            std::array<UINT16, 96> glyphs{};
            check(face->GetGlyphIndices(codes.data(), 96, glyphs.data()));
            DWRITE_GLYPH_METRICS glyph{};
            check(face->GetDesignGlyphMetrics(glyphs.data() + 16, 1, &glyph));

            const auto scale = [this](unsigned px) { return (px * dpi + 48) / 96; };
            const auto width = [&](unsigned px) { return static_cast<unsigned>(std::round(double(glyph.advanceWidth) * scale(px) / metrics.designUnitsPerEm)); };
            geometry         = {scale(16), scale(9), width(16), scale(20), width(20), scale(26), stride};
            const vk::Extent3D size{96 * geometry.title_width, geometry.title_height + geometry.height, 1};
            atlas.emplace(device, size, vk::Format::eR8Unorm, vk::ImageUsageFlagBits::eTransferDst | vk::ImageUsageFlagBits::eSampled, false);
            const auto bytes        = sizeof(Lines) + size.width * size.height;
            buffer                  = device.logical.createBuffer({.size = bytes, .usage = vk::BufferUsageFlagBits::eTransferSrc | vk::BufferUsageFlagBits::eStorageBuffer});
            const auto requirements = buffer.getMemoryRequirements();
            const auto flags        = vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent;
            memory                  = device.logical.allocateMemory({.allocationSize = requirements.size, .memoryTypeIndex = device.memory_type(requirements.memoryTypeBits, flags)});
            buffer.bindMemory(*memory, 0);

            std::vector<BYTE> pixels(size.width * size.height);
            for (bool title : {true, false}) {
                const auto em          = static_cast<float>(scale(title ? 20 : 16));
                const auto line_height = title ? geometry.title_height : geometry.height;
                const auto top         = title ? 0u : geometry.title_height;
                std::array<float, 96> advances;
                advances.fill(static_cast<float>(title ? geometry.title_width : geometry.width));
                const DWRITE_GLYPH_RUN run{.fontFace = face.Get(), .fontEmSize = em, .glyphCount = 96, .glyphIndices = glyphs.data(), .glyphAdvances = advances.data()};
                Microsoft::WRL::ComPtr<IDWriteGlyphRunAnalysis> analysis;
                const auto baseline = std::round(.5f * (line_height + em * (metrics.ascent - metrics.descent) / metrics.designUnitsPerEm));
                check(factory->CreateGlyphRunAnalysis(&run, 1.f, nullptr, DWRITE_RENDERING_MODE_NATURAL_SYMMETRIC, DWRITE_MEASURING_MODE_NATURAL, 0.f, baseline, &analysis));
                const RECT bounds{0, 0, static_cast<LONG>(size.width), static_cast<LONG>(line_height)};
                std::vector<BYTE> coverage(size.width * line_height * 3);
                check(analysis->CreateAlphaTexture(DWRITE_TEXTURE_CLEARTYPE_3x1, &bounds, coverage.data(), static_cast<UINT32>(coverage.size())));
                for (unsigned i = 0; i < size.width * line_height; ++i) {
                    const auto* rgb              = coverage.data() + i * 3;
                    pixels[top * size.width + i] = static_cast<BYTE>((rgb[0] + rgb[1] + rgb[2] + 1) / 3);
                }
            }

            auto* data = static_cast<BYTE*>(memory.mapMemory(0, bytes));
            std::memcpy(data + sizeof(Lines), pixels.data(), pixels.size());
            memory.unmapMemory();

            constexpr auto copy    = vk::PipelineStageFlagBits2::eCopy;
            constexpr auto write   = vk::AccessFlagBits2::eTransferWrite;
            constexpr auto target  = vk::ImageLayout::eTransferDstOptimal;
            constexpr auto sampled = vk::ImageLayout::eShaderReadOnlyOptimal;
            Image::barrier(command, *atlas->image, vk::ImageLayout::eUndefined, target, {}, {}, copy, write, vk::QueueFamilyIgnored, vk::QueueFamilyIgnored);
            const vk::BufferImageCopy region{.bufferOffset = sizeof(Lines), .imageSubresource = {.aspectMask = vk::ImageAspectFlagBits::eColor, .layerCount = 1}, .imageExtent = size};
            command.copyBufferToImage(*buffer, *atlas->image, target, region);
            Image::barrier(command, *atlas->image, target, sampled, copy, write, vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderSampledRead, vk::QueueFamilyIgnored, vk::QueueFamilyIgnored);

            const vk::DescriptorImageInfo texture{.imageView = *atlas->view, .imageLayout = sampled};
            const vk::DescriptorBufferInfo text{.buffer = *buffer, .range = sizeof(Lines)};
            const vk::WriteDescriptorSet writes[]{{.dstSet = *descriptors, .dstBinding = 0, .descriptorCount = 1, .descriptorType = vk::DescriptorType::eSampledImage, .pImageInfo = &texture}, {.dstSet = *descriptors, .dstBinding = 1, .descriptorCount = 1, .descriptorType = vk::DescriptorType::eStorageBuffer, .pBufferInfo = &text}};
            device.logical.updateDescriptorSets(writes, {});
        }
    };
}
