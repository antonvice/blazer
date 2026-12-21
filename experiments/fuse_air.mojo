"""Qwen3.5 decode on M4. Keep a head or a gate/up pair in one SIMD group."""
from max.gpu import global_idx
from max.gpu.primitives import warp
from std.ffi import external_call
from std.math import exp, sqrt
from solo_air import Bytes, Floats, Four, Out, project, swiglu


@always_inline
def gated[air: Bool](x: Floats, w: Floats, z: Floats, y: Out, eps: Float32):
    # 32 lanes x 4 values. The learned 128-wide scale is shared across heads.
    var i = global_idx.x * 4
    var a = x.unsafe_load[width=4](i)
    var g = z.unsafe_load[width=4](i)
    var scale = w.unsafe_load[width=4](i % 128)
    var sq = (a * a).reduce_add()
    var inv: Float32
    comptime if air:
        var total = external_call["air.simd_sum.f32", Float32](sq)
        inv = external_call["air.fast_rsqrt.f32", Float32](total / 128 + eps)
    else:
        inv = 1 / sqrt(warp.sum(sq) / 128 + eps)
    y.unsafe_store[width=4](i, (a * inv * scale) * (g / (1 + exp(-g))))


@always_inline
def tandem[lanes: Int](gate: Bytes, up: Bytes, x: Floats, y: Out):
    # Adjacent subgroups own opposite projections of the same output row.
    var lane = global_idx.x % lanes
    var row = global_idx.x // (lanes * 2)
    var first = (global_idx.x & lanes) == 0
    var weights = gate if first else up
    var pair = (lane // 4) & 1
    var col = (lane & 3) * 8
    var acc = Float32(0)
    for i in range(lane // 8, 10, lanes // 8):
        var k = i * 256 + pair * 64 + col
        var a = x.unsafe_load[width=8](k)
        var b = x.unsafe_load[width=8](k + 32)
        var c = x.unsafe_load[width=8](k + 128)
        var d = x.unsafe_load[width=8](k + 160)
        var sums = Four(a.reduce_add(), b.reduce_add(), c.reduce_add(), d.reduce_add())
        var tile = weights.unsafe_offset((row * 10 + i) * 144)
        acc += project[8, True](tile, pair, col, sums, a, b, c, d)
    comptime for i in range(4):
        comptime if (1 << i) < lanes:
            acc += warp.shuffle_xor(acc, UInt32(1 << i))
    var other = warp.shuffle_xor(acc, UInt32(lanes))
    if first and lane == 0:
        y.unsafe_store(row, swiglu(acc, other))
