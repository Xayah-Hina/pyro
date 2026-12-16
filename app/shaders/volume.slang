struct Parameters {
    float4 origin;
    float4 extent;
    float4 eye;
    float4 forward;
    float4 right;
    float4 up;
    uint straight_alpha;
};

[[vk::push_constant]] ConstantBuffer<Parameters> scene;
[[vk::binding(0)]] Texture3D<float2> density;
[[vk::binding(1)]] Texture3D<float> transmission;
[[vk::binding(2)]] [[vk::image_format("r16f")]] RWTexture3D<float> lighting;
[[vk::binding(3)]] SamplerState linear_clamp;
[[vk::binding(4)]] [[vk::image_format("rgba8")]] RWTexture2D<float4> color;

static const float extinction = 105.0;

[shader("compute")][numthreads(16, 8, 1)] void light(uint3 id : SV_DispatchThreadID) {
    uint3 size;
    lighting.GetDimensions(size.x, size.y, size.z);
    if (id.x >= size.x || id.y >= size.z) return;
    const float ds = length(scene.extent.xy / float2(size.xy));
    uint x         = id.x;
    float tau      = 0.0;
    for (int y = int(size.y) - 1; y >= 0; --y) {
        const uint3 cell  = uint3(x, y, id.y);
        const float3 uv   = (float3(cell) + 0.5) / float3(size);
        const float delta = extinction * ds * density.SampleLevel(linear_clamp, uv, 0).x;
        lighting[cell]    = exp(-tau - 0.5 * delta);
        tau += delta;
        if (++x == size.x) {
            x   = 0;
            tau = 0.0;
        }
    }
}

void integrate(uint3 id, bool compare) {
    uint2 size;
    color.GetDimensions(size.x, size.y);
    if (any(id.xy >= size)) return;

    const float2 pixel    = (float2(id.xy) + 0.5) / float2(size) * 2.0 - 1.0;
    const float3 ray      = normalize(scene.forward.xyz + pixel.x * scene.right.xyz - pixel.y * scene.up.xyz);
    const float3 origin   = scene.origin.xyz - scene.eye.xyz;
    const float3 near_box = origin / ray;
    const float3 far_box  = (origin + scene.extent.xyz) / ray;
    const float3 lo       = min(near_box, far_box);
    const float3 hi       = max(near_box, far_box);
    const float start     = max(0.0, max(lo.x, max(lo.y, lo.z)));
    const float end       = min(hi.x, min(hi.y, hi.z));

    float3 radiance = 0.0;
    float opacity   = 0.0;
    if (end > start) {
        const float3 inv_extent = rcp(scene.extent.xyz);
        const float step_size   = scene.extent.w;
        const int steps         = int(ceil((end - start) / step_size));
        const float ds          = (end - start) / steps;
        const float3 offset     = (ray * (start + 0.5 * ds) - origin) * inv_extent;
        const float3 increment  = ds * ray * inv_extent;
        for (int i = 0; i < steps; ++i) {
            const float3 uv = offset + float(i) * increment;
            const float2 q  = density.SampleLevel(linear_clamp, uv, 0);
            const float rho = compare ? max(q.x, q.y) : q.x;
            if (rho > 0.0) {
                const float alpha = 1.0 - exp(-(compare ? 60.0 : extinction) * ds * rho);
                float3 source;
                if (compare) source = q.xyy / rho;
                else {
                    const float shadow = transmission.SampleLevel(linear_clamp, uv, 0);
                    source             = lerp(float3(0.09, 0.115, 0.155), float3(1.0), shadow);
                }
                const float weight = (1.0 - opacity) * alpha;
                radiance += weight * source;
                opacity += weight;
                if (opacity > 0.999) break;
            }
        }
    }

    const bool transparent = scene.straight_alpha != 0;
    float3 linear          = radiance;
    float output_alpha     = 1.0;
    if (transparent) {
        output_alpha = round(opacity * 255.0) / 255.0;
        if (output_alpha == 0.0) {
            color[id.xy] = float4(0.0);
            return;
        }
        linear /= opacity;
    }
    const float3 srgb = select(linear <= 0.0031308, 12.92 * linear, 1.055 * pow(linear, 1.0 / 2.4) - 0.055);
    color[id.xy]      = float4(srgb, output_alpha);
}

[shader("compute")][numthreads(8, 8, 1)] void volume(uint3 id : SV_DispatchThreadID) { integrate(id, false); }

[shader("compute")][numthreads(8, 8, 1)] void vortex(uint3 id : SV_DispatchThreadID) { integrate(id, true); }
