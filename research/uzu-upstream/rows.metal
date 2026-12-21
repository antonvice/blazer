// Entry point for Uzu's open trellis decoder, one token with no gather.
#include "body.metal"
constant uint width [[function_constant(0)]];
constant uint bits [[function_constant(1)]];
constant uint restart [[function_constant(2)]];
kernel void decode(const device uint8_t *x [[buffer(0)]], const device float4 *sums [[buffer(1)]],
    const device float *scale [[buffer(2)]], const device uint8_t *codes [[buffer(3)]],
    const device uint8_t *scales [[buffer(4)]], constant OpenTrellisCodebook &book [[buffer(5)]],
    device bfloat *out [[buffer(6)]], constant uint &k [[buffer(7)]], constant uint &n [[buffer(8)]], constant uint &m [[buffer(10)]],
    constant TailBitingParams &unused [[buffer(9)]], uint block [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint group [[simdgroup_index_in_threadgroup]]) {
    GemmTrellisDecode<false>(x, sums, scale, codes, scales, book, unused, nullptr, n, n,
        out, m, k, n, n, 1, true, false, width, bits, restart, 0, 0, 0, block, lane, group);
}
