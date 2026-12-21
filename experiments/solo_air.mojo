"""One-token Q4_K gate + up + SwiGLU. Consume both halves of a scale header."""
from max.gpu import global_idx
from max.gpu.primitives import warp
from ffn_lane import Floats, swiglu
from ffn_pack import Bytes

comptime Out = Pointer[Float32, MutUntrackedOrigin]
comptime Pair = SIMD[DType.float32, 2]
comptime Four = SIMD[DType.float32, 4]


@always_inline
def dots[n: Int, words: Bool](
    q: Bytes, lo: SIMD[DType.float32, n], hi: SIMD[DType.float32, n]
) -> Pair:
    # Fold high nibble and odd byte shifts into the final FP32 factors.
    comptime if words:
        var data = q.unsafe_bitcast[UInt16]().unsafe_load[width=n // 2]()
        var s = Four(0)
        comptime for j in range(n // 2):
            s[0] += lo[2 * j] * Float32(data[j] & 15)
            s[1] += lo[2 * j + 1] * Float32(data[j] & 3840)
            s[2] += hi[2 * j] * Float32(data[j] & 240)
            s[3] += hi[2 * j + 1] * Float32(data[j] & 61440)
        return Pair(s[0] + s[1] / 256, s[2] / 16 + s[3] / 4096)
    else:
        var data = q.unsafe_load[width=n]()
        return Pair(
            (lo * (data & 15).cast[DType.float32]()).reduce_add(),
            (hi * (data & 240).cast[DType.float32]()).reduce_add() / 16,
        )


@always_inline
def project[n: Int, words: Bool](
    w: Bytes, pair: Int, col: Int, sums: Four, a: SIMD[DType.float32, n],
    b: SIMD[DType.float32, n], c: SIMD[DType.float32, n], d: SIMD[DType.float32, n],
) -> Float32:
    var dm = w.unsafe_bitcast[Float16]().unsafe_load[width=2]().cast[DType.float32]()
    var s = w.unsafe_load[width=2](4 + 2 * pair)
    var m = w.unsafe_load[width=2](8 + 2 * pair)
    var h = w.unsafe_load[width=2](12 + 2 * pair)
    var sc = ((h & 15) | ((s & 192) >> 2)).cast[DType.float32]()
    var mn = ((h >> 4) | ((m & 192) >> 2)).cast[DType.float32]()
    var q = w.unsafe_offset(16 + pair * 32 + col)
    var u = dots[n, words](q, a, b)
    var v = dots[n, words](q.unsafe_offset(64), c, d)
    var weighted = (u * (s & 63).cast[DType.float32]() + v * sc).reduce_add()
    var offset = (
        Pair(sums[0], sums[1]) * (m & 63).cast[DType.float32]()
        + Pair(sums[2], sums[3]) * mn
    ).reduce_add()
    return dm[0] * weighted - dm[1] * offset


@always_inline
def stream[n: Int, rows: Int, words: Bool, split: Bool = False](
    gate: Bytes, up: Bytes, x: Floats, y: Out
):
    # Each lane loads n packed bytes from each half of one superblock.
    # n=4 divides all ten blocks evenly. n=8 has one half-full iteration.
    comptime lanes = 64 // n
    # In split mode 16 lanes consume two blocks per iteration for five
    # full iterations. Neighboring halves work on distinct rows.
    comptime group = 16 if split else 32
    var lane = global_idx.x % group
    var row = (global_idx.x // group) * rows
    var pair = (lane // (32 // n)) & 1
    var col = (lane % (32 // n)) * n
    var acc = SIMD[DType.float32, 2 * rows](0)
    for i in range(lane // lanes, 10, group // lanes):
        var addr = i * 256 + pair * 64 + col
        var a = x.unsafe_load[width=n](addr)
        var b = x.unsafe_load[width=n](addr + 32)
        var c = x.unsafe_load[width=n](addr + 128)
        var d = x.unsafe_load[width=n](addr + 160)
        var sums = Four(a.reduce_add(), b.reduce_add(), c.reduce_add(), d.reduce_add())
        comptime for t in range(rows):
            var pos = ((row + t) * 10 + i) * 144
            acc[t] += project[n, words](gate.unsafe_offset(pos), pair, col, sums, a, b, c, d)
            acc[t + rows] += project[n, words](up.unsafe_offset(pos), pair, col, sums, a, b, c, d)
    comptime for j in range(rows):
        var g = acc[j]
        var u = acc[j + rows]
        comptime if split:
            var first = (global_idx.x & 16) == 0
            var g0 = warp.sum(g if first else Float32(0))
            var g1 = warp.sum(Float32(0) if first else g)
            var u0 = warp.sum(u if first else Float32(0))
            var u1 = warp.sum(Float32(0) if first else u)
            g = g0 if first else g1
            u = u0 if first else u1
        else:
            g = warp.sum(g)
            u = warp.sum(u)
        if lane == 0:
            y.unsafe_store(row + j, swiglu(g, u))
