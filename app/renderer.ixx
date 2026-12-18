export module app.renderer;

import std;
import vulkan;
import simulation;
import app.device;
import app.volume;

export namespace pyro::app {
    enum struct Output : std::uint32_t { OpaqueBlack, StraightAlpha };

    struct Camera {
        std::array<float, 3> target{0.f, .5f, 0.f};
        float azimuth      = .45f;
        float elevation    = .12f;
        float roll         = 0.f;
        float distance     = 1.92f;
        float vertical_fov = 35.f;
    };

    struct Renderer {
        vk::Extent2D size{};
        std::optional<Image> color;

        Renderer(Device& device, Volume& volume, const DomainGeometry& domain, vk::Extent2D extent)
            : device(device),
              volume(volume),
              origin(domain.origin),
              physical_extent(domain.extent),
              light(device, vk::Extent3D{(volume.size.width + 1) / 2, (volume.size.height + 1) / 2, (volume.size.depth + 1) / 2}, vk::Format::eR16Sfloat, vk::ImageUsageFlagBits::eStorage | vk::ImageUsageFlagBits::eSampled, false) {
            sampler              = device.logical.createSampler({.magFilter = vk::Filter::eLinear, .minFilter = vk::Filter::eLinear, .addressModeU = vk::SamplerAddressMode::eClampToEdge, .addressModeV = vk::SamplerAddressMode::eClampToEdge, .addressModeW = vk::SamplerAddressMode::eClampToEdge});
            constexpr auto stage = vk::ShaderStageFlagBits::eCompute;
            constexpr vk::DescriptorSetLayoutBinding bindings[]{{0, vk::DescriptorType::eSampledImage, 1, stage}, {1, vk::DescriptorType::eSampledImage, 1, stage}, {2, vk::DescriptorType::eStorageImage, 1, stage}, {3, vk::DescriptorType::eSampler, 1, stage}, {4, vk::DescriptorType::eStorageImage, 1, stage}};
            layout = device.logical.createDescriptorSetLayout({.bindingCount = std::size(bindings), .pBindings = bindings});
            constexpr vk::DescriptorPoolSize sizes[]{{vk::DescriptorType::eSampledImage, 2}, {vk::DescriptorType::eStorageImage, 2}, {vk::DescriptorType::eSampler, 1}};
            pool        = device.logical.createDescriptorPool({.flags = vk::DescriptorPoolCreateFlagBits::eFreeDescriptorSet, .maxSets = 1, .poolSizeCount = std::size(sizes), .pPoolSizes = sizes});
            descriptors = std::move(device.logical.allocateDescriptorSets({.descriptorPool = *pool, .descriptorSetCount = 1, .pSetLayouts = &*layout}).front());
            const vk::DescriptorImageInfo density{.imageView = *volume.density.view, .imageLayout = vk::ImageLayout::eGeneral};
            const vk::DescriptorImageInfo filtering{.sampler = *sampler};
            const vk::DescriptorImageInfo shadow{.imageView = *light.view, .imageLayout = vk::ImageLayout::eGeneral};
            const vk::WriteDescriptorSet writes[]{{.dstSet = *descriptors, .dstBinding = 0, .descriptorCount = 1, .descriptorType = bindings[0].descriptorType, .pImageInfo = &density}, {.dstSet = *descriptors, .dstBinding = 3, .descriptorCount = 1, .descriptorType = bindings[3].descriptorType, .pImageInfo = &filtering}, {.dstSet = *descriptors, .dstBinding = 1, .descriptorCount = 1, .descriptorType = bindings[1].descriptorType, .pImageInfo = &shadow}, {.dstSet = *descriptors, .dstBinding = 2, .descriptorCount = 1, .descriptorType = bindings[2].descriptorType, .pImageInfo = &shadow}};
            device.logical.updateDescriptorSets(writes, {});

            constexpr vk::PushConstantRange constants{stage, 0, sizeof(Parameters)};
            pipeline_layout = device.logical.createPipelineLayout({.setLayoutCount = 1, .pSetLayouts = &*layout, .pushConstantRangeCount = 1, .pPushConstantRanges = &constants});
            light_pipeline  = device.pipeline(*pipeline_layout, "light.spv");
            volume_pipeline = device.pipeline(*pipeline_layout, "volume.spv");
            resize(extent);
        }

        void resize(vk::Extent2D extent) {
            size = extent;
            color.emplace(device, vk::Extent3D{size.width, size.height, 1}, vk::Format::eR8G8B8A8Unorm, vk::ImageUsageFlagBits::eStorage | vk::ImageUsageFlagBits::eTransferSrc, false);
            const vk::DescriptorImageInfo output{.imageView = *color->view, .imageLayout = vk::ImageLayout::eGeneral};
            device.logical.updateDescriptorSets(vk::WriteDescriptorSet{.dstSet = *descriptors, .dstBinding = 4, .descriptorCount = 1, .descriptorType = vk::DescriptorType::eStorageImage, .pImageInfo = &output}, {});
        }

        void render(vk::CommandBuffer command, const Camera& camera, Output output) {
            const auto& o  = origin;
            const auto& e  = physical_extent;
            const float sa = std::sin(camera.azimuth), ca = std::cos(camera.azimuth);
            const float se = std::sin(camera.elevation), ce = std::cos(camera.elevation);
            const float sr = std::sin(camera.roll), cr = std::cos(camera.roll);
            const float h        = std::tan(camera.vertical_fov * std::numbers::pi_v<float> / 360.f);
            const float w        = h * size.width / size.height;
            const float distance = camera.distance;
            const Parameters params{{o[0], o[1], o[2], 0.f}, {e[0], e[1], e[2], std::min({e[0] / volume.size.width, e[1] / volume.size.height, e[2] / volume.size.depth})}, {camera.target[0] + distance * sa * ce, camera.target[1] + distance * se, camera.target[2] + distance * ca * ce, 0.f}, {-sa * ce, -se, -ca * ce, 0.f}, {w * (cr * ca - sr * se * sa), w * sr * ce, -w * (cr * sa + sr * se * ca), 0.f}, {-h * (sr * ca + cr * se * sa), h * cr * ce, h * (sr * sa - cr * se * ca), 0.f}, output};
            constexpr auto bind     = vk::PipelineBindPoint::eCompute;
            constexpr auto compute  = vk::PipelineStageFlagBits2::eComputeShader;
            constexpr auto sample   = vk::AccessFlagBits2::eShaderSampledRead;
            constexpr auto write    = vk::AccessFlagBits2::eShaderStorageWrite;
            constexpr auto general  = vk::ImageLayout::eGeneral;
            constexpr auto transfer = vk::PipelineStageFlagBits2::eAllTransfer;
            command.bindDescriptorSets(bind, *pipeline_layout, 0, *descriptors, {});
            command.pushConstants(*pipeline_layout, vk::ShaderStageFlagBits::eCompute, 0, sizeof(params), &params);
            if (volume.acquire(command)) {
                Image::barrier(command, *light.image, vk::ImageLayout::eUndefined, general, compute, sample, compute, write, vk::QueueFamilyIgnored, vk::QueueFamilyIgnored);
                command.bindPipeline(bind, *light_pipeline);
                command.dispatch(((volume.size.width + 1) / 2 + 15) / 16, ((volume.size.depth + 1) / 2 + 7) / 8, 1);
                Image::barrier(command, *light.image, general, general, compute, write, compute, sample, vk::QueueFamilyIgnored, vk::QueueFamilyIgnored);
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
        std::array<float, 3> origin, physical_extent;
        Image light;
        vk::raii::Sampler sampler{nullptr};
        vk::raii::DescriptorSetLayout layout{nullptr};
        vk::raii::DescriptorPool pool{nullptr};
        vk::raii::DescriptorSet descriptors{nullptr};
        vk::raii::PipelineLayout pipeline_layout{nullptr};
        vk::raii::Pipeline light_pipeline{nullptr}, volume_pipeline{nullptr};
    };
}
