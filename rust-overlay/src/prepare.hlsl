// DXGI is BGRA_UNORM. The shader sees logical, already normalized RGBA channels.
Texture2D<float4> desktop : register(t0);
SamplerState linearClamp : register(s0);
RWBuffer<float> planes : register(u0);

[numthreads(16, 16, 1)]
void main(uint3 p : SV_DispatchThreadID) {
    if (p.x >= WIDTH || p.y >= HEIGHT) return;
    float2 uv = (float2(p.xy) + 0.5 - float2(LEFT, TOP)) / float2(RESIZED_W, RESIZED_H);
    float3 rgb = 114.0 / 255.0;
    if (all(uv >= 0.0) && all(uv < 1.0))
        rgb = desktop.SampleLevel(linearClamp, uv, 0).rgb;
    uint i = p.y * WIDTH + p.x;
    planes[i] = rgb.r;
    planes[i + WIDTH * HEIGHT] = rgb.g;
    planes[i + WIDTH * HEIGHT * 2] = rgb.b;
}
