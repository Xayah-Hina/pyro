struct Layout {
    uint margin;
    uint gap;
    uint width;
    uint height;
    uint title_width;
    uint title_height;
    uint stride;
    uint simulation;
    uint transfer;
};

[[vk::push_constant]] ConstantBuffer<Layout> layout;
[[vk::binding(0)]] Texture2D<float> atlas;
[[vk::binding(1)]] ByteAddressBuffer lines;
[[vk::binding(2)]] [[vk::image_format("rgba8")]] RWTexture2D<float4> color;

[shader("compute")][numthreads(8, 8, 1)] void hud(uint3 id : SV_DispatchThreadID) {
    uint2 size;
    color.GetDimensions(size.x, size.y);
    const uint2 pixel = id.xy + layout.margin;
    if (any(pixel >= size)) return;

    const bool title  = id.y < layout.title_height;
    const uint width  = title ? layout.title_width : layout.width;
    const uint column = id.x / width;
    if (column >= layout.stride) return;
    uint row = 0;
    uint y   = id.y;
    if (!title) {
        y -= layout.title_height;
        const uint first = (layout.simulation - 1) * layout.height;
        const uint last  = (layout.transfer - 1) * layout.height;
        if (y >= first) {
            if (y < first + layout.gap) return;
            y -= layout.gap;
        }
        if (y >= last) {
            if (y < last + layout.gap) return;
            y -= layout.gap;
        }
        row = 1 + y / layout.height;
        if (row >= 12) return;
        y = y % layout.height + layout.title_height;
    }
    const uint offset = row * layout.stride + column;
    const uint code   = (lines.Load(offset & ~3u) >> (8 * (offset & 3))) & 255;
    if (code <= 32) return;
    const uint x         = (code - 32) * width + id.x % width;
    const float coverage = atlas.Load(int3(x, y, 0));
    if (coverage == 0.0) return;
    const bool total  = row == layout.simulation || row >= layout.transfer;
    const float shade = title ? 0.97 : row == 1 ? 0.62 : total ? 0.87 : column >= 16 ? 0.81 : 0.65;
    const float3 base = color[pixel].rgb;
    float3 ink        = float3(shade);
    if (layout.simulation == 4 && row == 3) ink = column < 16 ? float3(1.0, 0.38, 0.38) : float3(0.27, 0.91, 0.96);
    color[pixel] = float4(lerp(base, ink, coverage), 1.0);
}
