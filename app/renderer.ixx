export module app.renderer;

import std;
import vulkan;
import app.device;
import app.volume;

export namespace pyro::app {
    enum struct Output : std::uint32_t { OpaqueBlack, StraightAlpha };

    struct Camera {
        float azimuth      = .45f;
        float elevation    = .12f;
        float distance     = 1.92f;
        float vertical_fov = 35.f;
    };

    struct Renderer {
        Camera camera;
        vk::Extent2D size{};
        std::optional<Image> color;
        std::uint64_t visible{};

        Renderer(Device& device, Volume& volume, vk::Extent2D extent)
            : device(device),
              volume(volume) {
            if (volume.grid.format == CudaVolume::Format::Density) {
                const unsigned n = volume.grid.size / 2;
                light.emplace(device, vk::Extent3D{n, n, n}, vk::Format::eR16Sfloat, vk::ImageUsageFlagBits::eStorage | vk::ImageUsageFlagBits::eSampled, false);
            } else camera = {.azimuth = 0.f, .elevation = 0.f, .distance = .73f};
            sampler              = device.logical.createSampler({.magFilter = vk::Filter::eLinear, .minFilter = vk::Filter::eLinear, .addressModeU = vk::SamplerAddressMode::eClampToEdge, .addressModeV = vk::SamplerAddressMode::eClampToEdge, .addressModeW = vk::SamplerAddressMode::eClampToEdge});
            constexpr auto stage = vk::ShaderStageFlagBits::eCompute;
            constexpr vk::DescriptorSetLayoutBinding bindings[]{{0, vk::DescriptorType::eSampledImage, 1, stage}, {1, vk::DescriptorType::eSampledImage, 1, stage}, {2, vk::DescriptorType::eStorageImage, 1, stage}, {3, vk::DescriptorType::eSampler, 1, stage}, {4, vk::DescriptorType::eStorageImage, 1, stage}};
            layout = device.logical.createDescriptorSetLayout({.bindingCount = std::size(bindings), .pBindings = bindings});
            constexpr vk::DescriptorPoolSize sizes[]{{vk::DescriptorType::eSampledImage, 2}, {vk::DescriptorType::eStorageImage, 2}, {vk::DescriptorType::eSampler, 1}};
            pool        = device.logical.createDescriptorPool({.flags = vk::DescriptorPoolCreateFlagBits::eFreeDescriptorSet, .maxSets = 1, .poolSizeCount = std::size(sizes), .pPoolSizes = sizes});
            descriptors = std::move(device.logical.allocateDescriptorSets({.descriptorPool = *pool, .descriptorSetCount = 1, .pSetLayouts = &*layout}).front());
            const vk::DescriptorImageInfo density{.imageView = *volume.density.view, .imageLayout = vk::ImageLayout::eGeneral};
            const vk::DescriptorImageInfo filtering{.sampler = *sampler};
            const vk::DescriptorImageInfo shadow{.imageView = light ? *light->view : vk::ImageView{}, .imageLayout = vk::ImageLayout::eGeneral};
            const vk::WriteDescriptorSet writes[]{{.dstSet = *descriptors, .dstBinding = 0, .descriptorCount = 1, .descriptorType = bindings[0].descriptorType, .pImageInfo = &density}, {.dstSet = *descriptors, .dstBinding = 3, .descriptorCount = 1, .descriptorType = bindings[3].descriptorType, .pImageInfo = &filtering}, {.dstSet = *descriptors, .dstBinding = 1, .descriptorCount = 1, .descriptorType = bindings[1].descriptorType, .pImageInfo = &shadow}, {.dstSet = *descriptors, .dstBinding = 2, .descriptorCount = 1, .descriptorType = bindings[2].descriptorType, .pImageInfo = &shadow}};
            device.logical.updateDescriptorSets({light ? 4u : 2u, writes}, {});

            constexpr vk::PushConstantRange constants{stage, 0, sizeof(Parameters)};
            pipeline_layout = device.logical.createPipelineLayout({.setLayoutCount = 1, .pSetLayouts = &*layout, .pushConstantRangeCount = 1, .pPushConstantRanges = &constants});
            if (light) light_pipeline = device.pipeline(*pipeline_layout, "light.spv");
            volume_pipeline = device.pipeline(*pipeline_layout, light ? "volume.spv" : "vortex.spv");
            resize(extent);
        }

        void resize(vk::Extent2D extent) {
            size = extent;
            color.emplace(device, vk::Extent3D{size.width, size.height, 1}, vk::Format::eR8G8B8A8Unorm, vk::ImageUsageFlagBits::eStorage | vk::ImageUsageFlagBits::eTransferSrc, false);
            const vk::DescriptorImageInfo output{.imageView = *color->view, .imageLayout = vk::ImageLayout::eGeneral};
            device.logical.updateDescriptorSets(vk::WriteDescriptorSet{.dstSet = *descriptors, .dstBinding = 4, .descriptorCount = 1, .descriptorType = vk::DescriptorType::eStorageImage, .pImageInfo = &output}, {});
        }

        void render(vk::CommandBuffer command, Output output) {
            const auto& o  = volume.grid.origin;
            const auto& e  = volume.grid.extent;
            const float sa = std::sin(camera.azimuth), ca = std::cos(camera.azimuth);
            const float se = std::sin(camera.elevation), ce = std::cos(camera.elevation);
            const float h        = std::tan(camera.vertical_fov * std::numbers::pi_v<float> / 360.f);
            const float w        = h * size.width / size.height;
            const float distance = camera.distance * std::ranges::max(e);
            const Parameters params{{o[0], o[1], o[2], 0.f}, {e[0], e[1], e[2], std::ranges::min(e) / volume.grid.size}, {o[0] + .5f * e[0] + distance * sa * ce, o[1] + .5f * e[1] + distance * se, o[2] + .5f * e[2] + distance * ca * ce, 0.f}, {-sa * ce, -se, -ca * ce, 0.f}, {w * ca, 0.f, -w * sa, 0.f}, {-h * se * sa, h * ce, -h * se * ca, 0.f}, output};
            constexpr auto bind     = vk::PipelineBindPoint::eCompute;
            constexpr auto compute  = vk::PipelineStageFlagBits2::eComputeShader;
            constexpr auto sample   = vk::AccessFlagBits2::eShaderSampledRead;
            constexpr auto write    = vk::AccessFlagBits2::eShaderStorageWrite;
            constexpr auto general  = vk::ImageLayout::eGeneral;
            constexpr auto transfer = vk::PipelineStageFlagBits2::eAllTransfer;
            command.bindDescriptorSets(bind, *pipeline_layout, 0, *descriptors, {});
            command.pushConstants(*pipeline_layout, vk::ShaderStageFlagBits::eCompute, 0, sizeof(params), &params);
            if (visible != volume.ready) {
                Image::barrier(command, *volume.density.image, general, general, {}, {}, compute, sample, vk::QueueFamilyExternal, device.family);
                if (light) {
                    Image::barrier(command, *light->image, vk::ImageLayout::eUndefined, general, compute, sample, compute, write, vk::QueueFamilyIgnored, vk::QueueFamilyIgnored);
                    command.bindPipeline(bind, *light_pipeline);
                    command.dispatch((volume.grid.size / 2 + 15) / 16, (volume.grid.size / 2 + 7) / 8, 1);
                    Image::barrier(command, *light->image, general, general, compute, write, compute, sample, vk::QueueFamilyIgnored, vk::QueueFamilyIgnored);
                }
                visible = volume.ready;
            }
            Image::barrier(command, *color->image, vk::ImageLayout::eUndefined, general, transfer, vk::AccessFlagBits2::eTransferRead, compute, write, vk::QueueFamilyIgnored, vk::QueueFamilyIgnored);
            command.bindPipeline(bind, *volume_pipeline);
            command.dispatch((size.width + 7) / 8, (size.height + 7) / 8, 1);
        }

        void prepare_transfer(vk::CommandBuffer command) const { Image::barrier(command, *color->image, vk::ImageLayout::eGeneral, vk::ImageLayout::eTransferSrcOptimal, vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderStorageWrite, vk::PipelineStageFlagBits2::eAllTransfer, vk::AccessFlagBits2::eTransferRead, vk::QueueFamilyIgnored, vk::QueueFamilyIgnored); }

    private:
        struct Parameters {
            std::array<float, 4> origin, extent, eye, forward, right, up;
            Output output;
        };

        Device& device;
        Volume& volume;
        std::optional<Image> light;
        vk::raii::Sampler sampler{nullptr};
        vk::raii::DescriptorSetLayout layout{nullptr};
        vk::raii::DescriptorPool pool{nullptr};
        vk::raii::DescriptorSet descriptors{nullptr};
        vk::raii::PipelineLayout pipeline_layout{nullptr};
        vk::raii::Pipeline light_pipeline{nullptr}, volume_pipeline{nullptr};
    };
}
