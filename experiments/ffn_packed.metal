#include <metal_stdlib>
using namespace metal;

struct Pair {
    half2 d;
    uchar4 scales;
    uchar4 q[8];
};
static_assert(sizeof(Pair) == 40, "Mojo packed group layout");

inline float project(device const Pair &b, uint offset, float4 a, float4 b0,
                     float4 c, float4 d, float2 sums) {
    uchar4 x = b.q[offset], y = b.q[offset + 1];
    float2 xq = float2(dot(a, float4(x & 15)) + dot(b0, float4(y & 15)),
                       dot(c, float4(x >> 4)) + dot(d, float4(y >> 4)));
    float4 s = float4(b.scales);
    return float(b.d.x) * dot(xq, s.xy) - float(b.d.y) * dot(sums, s.zw);
}

kernel void fused(device const Pair *gate [[buffer(0)]],
                  device const Pair *up [[buffer(1)]],
                  device const float4 *input [[buffer(2)]],
                  device float *out [[buffer(3)]],
                  constant uint &blocks [[buffer(4)]],
                  uint tid [[thread_position_in_grid]]) {
    uint row = tid >> 5, lane = tid & 31, offset = 2 * (lane & 3);
    float2 acc = 0;
    for (uint i = lane >> 2; i < 4 * blocks; i += 8) {
        uint base = i * 16 + offset;
        float4 a = input[base], b = input[base + 1], c = input[base + 8], d = input[base + 9];
        float2 sums(dot(a + b, float4(1)), dot(c + d, float4(1)));
        uint j = row * 4 * blocks + i;
        acc.x += project(gate[j], offset, a, b, c, d, sums);
        acc.y += project(up[j], offset, a, b, c, d, sums);
    }
    acc = simd_sum(acc);
    if (!lane) out[row] = acc.x * acc.y / (1.f + exp(-acc.x));
}
