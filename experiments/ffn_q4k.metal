// Single-token gate and up projections, followed by SwiGLU. The two matrices
// share one input vector. Each SIMD group computes one output element.
#include <metal_stdlib>
using namespace metal;

struct Q4K {
    half d, dmin;
    uchar scales[12];
    uchar4 q[32];
};
static_assert(sizeof(Q4K) == 144, "GGUF Q4_K block layout");

inline float2 scale_min(device const uchar *s, uint g) {
    if (g < 4) return float2(s[g] & 63, s[g + 4] & 63);
    return float2((s[g+4] & 15) | ((s[g-4] >> 6) << 4),
                  (s[g+4] >> 4) | ((s[g] >> 6) << 4));
}

inline float project(device const Q4K &b, uint pair, uint offset,
                     float4 lo, float4 hi, float2 sums) {
    uchar4 packed = b.q[pair * 8 + offset];
    float2 xq = float2(dot(lo, float4(packed & 15)), dot(hi, float4(packed >> 4)));
    float2 a = scale_min(b.scales, 2 * pair);
    float2 c = scale_min(b.scales, 2 * pair + 1);
    return float(b.d) * dot(xq, float2(a.x, c.x))
         - float(b.dmin) * dot(sums, float2(a.y, c.y));
}

kernel void fused(device const Q4K *gate [[buffer(0)]],
                  device const Q4K *up [[buffer(1)]],
                  device const float4 *input [[buffer(2)]],
                  device float *out [[buffer(3)]],
                  constant uint &blocks [[buffer(4)]],
                  uint tid [[thread_position_in_grid]]) {
    uint row = tid >> 5, lane = tid & 31;
    uint pair = lane >> 3, offset = lane & 7;
    float2 acc = 0;
    for (uint i = 0; i < blocks; ++i) {
        uint base = i * 64 + pair * 16 + offset;
        float4 lo = input[base], hi = input[base + 8];
        float2 sums(dot(lo, float4(1)), dot(hi, float4(1)));
        uint j = row * blocks + i;
        acc.x += project(gate[j], pair, offset, lo, hi, sums);
        acc.y += project(up[j], pair, offset, lo, hi, sums);
    }
    acc = simd_sum(acc);
    if (!lane) out[row] = acc.x * acc.y / (1.f + exp(-acc.x));
}
