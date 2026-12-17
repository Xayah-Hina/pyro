module;
#include <Windows.h>
#include <dwrite.h>
#include <wrl/client.h>

export module app.hud;

import std;
import vulkan;
import app.device;
import app.scene;

export namespace pyro::app {
    struct Hud {
        struct Layout {
            unsigned margin, gap, width, height, title_width, title_height, stride, rows, simulation, transfer;
        };

        vk::raii::QueryPool queries;
        Layout geometry{};
        vk::Extent2D extent{};

        Hud(Device& device, const Scene& scene)
            : queries(device.logical, vk::QueryPoolCreateInfo{.queryType = vk::QueryType::eTimestamp, .queryCount = 2}),
              device(device),
              title(scene.title),
              grid_size(scene.simulation.domain.resolution[0]),
              tick_ms(device.physical.getProperties().limits.timestampPeriod * 1.e-6),
              sum(Metrics::Field + scene.simulation.fields.size() + 2),
              mean(sum.size()),
              lines((sum.size() + 3) * stride) {
            for (const auto& field : scene.simulation.fields) labels.emplace_back("  " + field.name);
            previous.resize(sum.size() - 1);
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

        ~Hud() {
            if (mapped) memory.unmapMemory();
        }

        void bind(vk::ImageView color) const {
            const vk::DescriptorImageInfo output{.imageView = color, .imageLayout = vk::ImageLayout::eGeneral};
            device.logical.updateDescriptorSets(vk::WriteDescriptorSet{.dstSet = *descriptors, .dstBinding = 2, .descriptorCount = 1, .descriptorType = vk::DescriptorType::eStorageImage, .pImageInfo = &output}, {});
        }

        void presented(const Metrics& frame, float transfer_ms) {
            pending = true;
            std::ranges::copy(frame.ms, previous.begin());
            previous.back() = transfer_ms;
            presented_at    = std::chrono::steady_clock::now();
        }

        void collect(bool restart) {
            if (std::exchange(pending, false)) {
                std::uint64_t ticks[2];
                const auto result = queries.getResults(0, 2, sizeof(ticks), ticks, sizeof(ticks[0]), vk::QueryResultFlagBits::e64);
                if (result != vk::Result::eSuccess) throw std::runtime_error("Render timestamps unavailable");
                if (start != std::chrono::steady_clock::time_point{}) {
                    const double elapsed = std::chrono::duration<double, std::milli>(presented_at - start).count();
                    for (unsigned i = 0; i < previous.size(); ++i) sum[i] += previous[i];
                    sum.back() += (ticks[1] - ticks[0]) * tick_ms;
                    ++samples;
                    if (elapsed < 250. && frame_ms && !restart) return;
                    frame_ms = elapsed / samples;
                    for (unsigned i = 0; i < mean.size(); ++i) mean[i] = sum[i] / samples;
                }
            } else if (!restart) return;
            start = restart ? std::chrono::steady_clock::time_point{} : presented_at;
            std::ranges::fill(sum, 0.);
            samples = 0;
            dirty   = true;
        }

        void prepare(vk::CommandBuffer command, unsigned window_dpi, const Metrics& metrics, bool paused) {
            if (dpi != window_dpi) {
                dpi = window_dpi;
                build_atlas(command);
                dirty = true;
            }
            if (!dirty) return;
            dirty = false;
            std::ranges::fill(lines, char{});
            unsigned row{}, width{};
            const auto write = [&](std::string_view text) {
                text  = text.substr(0, stride);
                width = std::max(width, static_cast<unsigned>(text.size()) * (row ? geometry.width : geometry.title_width));
                std::ranges::copy(text, lines.data() + row++ * stride);
            };
            const auto stage = [&](std::size_t index, std::string_view label) {
                const auto unit = index == Metrics::Simulation || index >= mean.size() - 2 ? " ms" : "";
                if (frame_ms) write(std::format("{:<16}{:>7.2f}{}", label, mean[index], unit));
                else write(std::format("{:<16}{:>7}{}", label, "--", unit));
            };
            if (paused) write("PAUSED");
            else if (frame_ms) write(std::format("{:.1f} FPS   {:.2f} ms", 1000. / frame_ms, frame_ms));
            else write("-- FPS   -- ms");
            write(std::format("{}\x7f MAC   Step {}   {:.3f} s", grid_size, metrics.step, metrics.time));
            if (!title.empty()) write(title);
            geometry.simulation = row;
            constexpr std::array<std::string_view, Metrics::Field> stages{"Simulation", "  Velocity", "  Forces", "  Pressure", "  Projection", "  Sources"};
            for (unsigned i = 0; i < Metrics::Sources; ++i)
                if (metrics.active[i]) stage(i, stages[i]);
            for (std::size_t i = 0; i < labels.size(); ++i) stage(Metrics::Field + i, std::string_view(labels[i]).substr(0, 16));
            if (metrics.active[Metrics::Sources]) stage(Metrics::Sources, stages[Metrics::Sources]);
            geometry.transfer = row;
            stage(mean.size() - 2, "Transfer");
            stage(mean.size() - 1, "Rendering");
            geometry.rows = row;
            extent        = {width, geometry.title_height + (row - 1) * geometry.height + 2 * geometry.gap};
            std::memcpy(mapped, lines.data(), lines.size());
        }

        void draw(vk::CommandBuffer command) const {
            command.bindPipeline(vk::PipelineBindPoint::eCompute, *pipeline);
            command.bindDescriptorSets(vk::PipelineBindPoint::eCompute, *pipeline_layout, 0, *descriptors, {});
            command.pushConstants(*pipeline_layout, vk::ShaderStageFlagBits::eCompute, 0, sizeof(geometry), &geometry);
            command.dispatch((extent.width + 7) / 8, (extent.height + 7) / 8, 1);
        }

    private:
        static constexpr unsigned stride = 40;

        Device& device;
        const std::string& title;
        const unsigned grid_size;
        std::vector<std::string> labels;
        const double tick_ms;
        vk::raii::DescriptorSetLayout layout{nullptr};
        vk::raii::DescriptorPool pool{nullptr};
        vk::raii::DescriptorSet descriptors{nullptr};
        vk::raii::PipelineLayout pipeline_layout{nullptr};
        vk::raii::Pipeline pipeline{nullptr};
        std::optional<Image> atlas;
        vk::raii::DeviceMemory memory{nullptr};
        vk::raii::Buffer buffer{nullptr};
        std::byte* mapped{};
        unsigned dpi{};
        bool pending{}, dirty = true;
        std::vector<float> previous;
        std::chrono::steady_clock::time_point start{}, presented_at{};
        std::vector<double> sum, mean;
        std::vector<char> lines;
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
            const auto bytes        = lines.size() + size.width * size.height;
            buffer                  = device.logical.createBuffer({.size = bytes, .usage = vk::BufferUsageFlagBits::eTransferSrc | vk::BufferUsageFlagBits::eStorageBuffer});
            const auto requirements = buffer.getMemoryRequirements();
            const auto flags        = vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent;
            if (mapped) {
                memory.unmapMemory();
                mapped = nullptr;
            }
            memory = device.logical.allocateMemory({.allocationSize = requirements.size, .memoryTypeIndex = device.memory_type(requirements.memoryTypeBits, flags)});
            buffer.bindMemory(*memory, 0);

            std::vector<BYTE> pixels(size.width * size.height);
            for (bool heading : {true, false}) {
                const auto em          = static_cast<float>(scale(heading ? 20 : 16));
                const auto line_height = heading ? geometry.title_height : geometry.height;
                const auto top         = heading ? 0u : geometry.title_height;
                std::array<float, 96> advances;
                advances.fill(static_cast<float>(heading ? geometry.title_width : geometry.width));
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

            mapped = static_cast<std::byte*>(memory.mapMemory(0, bytes));
            std::memcpy(mapped + lines.size(), pixels.data(), pixels.size());

            constexpr auto copy    = vk::PipelineStageFlagBits2::eCopy;
            constexpr auto write   = vk::AccessFlagBits2::eTransferWrite;
            constexpr auto target  = vk::ImageLayout::eTransferDstOptimal;
            constexpr auto sampled = vk::ImageLayout::eShaderReadOnlyOptimal;
            Image::barrier(command, *atlas->image, vk::ImageLayout::eUndefined, target, {}, {}, copy, write, vk::QueueFamilyIgnored, vk::QueueFamilyIgnored);
            const vk::BufferImageCopy region{.bufferOffset = lines.size(), .imageSubresource = {.aspectMask = vk::ImageAspectFlagBits::eColor, .layerCount = 1}, .imageExtent = size};
            command.copyBufferToImage(*buffer, *atlas->image, target, region);
            Image::barrier(command, *atlas->image, target, sampled, copy, write, vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderSampledRead, vk::QueueFamilyIgnored, vk::QueueFamilyIgnored);

            const vk::DescriptorImageInfo texture{.imageView = *atlas->view, .imageLayout = sampled};
            const vk::DescriptorBufferInfo text{.buffer = *buffer, .range = lines.size()};
            const vk::WriteDescriptorSet writes[]{{.dstSet = *descriptors, .dstBinding = 0, .descriptorCount = 1, .descriptorType = vk::DescriptorType::eSampledImage, .pImageInfo = &texture}, {.dstSet = *descriptors, .dstBinding = 1, .descriptorCount = 1, .descriptorType = vk::DescriptorType::eStorageBuffer, .pBufferInfo = &text}};
            device.logical.updateDescriptorSets(writes, {});
        }
    };
}
