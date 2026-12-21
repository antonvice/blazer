"""Single-position Qwen matvecs. Operate directly on the mapped GGUF blocks."""
from max.gpu import global_idx
from max.gpu.primitives import warp
from ffn_lane import Floats
from ffn_pack import Bytes
from solo_air import Four, Pair, Out, project

comptime V = SIMD[DType.float32, 8]
comptime Words = SIMD[DType.uint16, 4]


@always_inline
def masked(x: V, q: Words, mask: UInt16) -> Float32:
    # Keep both bytes in each UInt16 while inserting their high bits.
    var even = Float32(0)
    var odd = Float32(0)
    comptime for j in range(4):
        even += x[2 * j] * Float32(q[j] & mask)
        odd += x[2 * j + 1] * Float32(q[j] & (mask << 8))
    return even + odd / 256


@always_inline
def five(w: Bytes, pair: Int, col: Int, sums: Four, a: V, b: V, c: V, d: V) -> Float32:
    var dm = w.unsafe_bitcast[Float16]().unsafe_load[width=2]().cast[DType.float32]()
    var s = w.unsafe_load[width=2](4 + 2 * pair)
    var m = w.unsafe_load[width=2](8 + 2 * pair)
    var h = w.unsafe_load[width=2](12 + 2 * pair)
    var sc = ((h & 15) | ((s & 192) >> 2)).cast[DType.float32]()
    var mn = ((h >> 4) | ((m & 192) >> 2)).cast[DType.float32]()
    var words = w.unsafe_bitcast[UInt16]()
    var high = words.unsafe_load[width=4](8 + col // 2) >> Words(UInt16(pair * 2))
    var q = words.unsafe_load[width=4](24 + pair * 16 + col // 2)
    var r = words.unsafe_load[width=4](56 + pair * 16 + col // 2)
    var lo = Pair(
        masked(a, (q & 3855) | ((high & 257) << 4), 31),
        masked(b, (q >> 4) & 3855 | ((high & 514) << 3), 31),
    )
    var hi = Pair(
        masked(c, (r & 3855) | (high & 4112), 31),
        masked(d, (r >> 4) & 3855 | ((high & 8224) >> 1), 31),
    )
    var dot = (lo * (s & 63).cast[DType.float32]() + hi * sc).reduce_add()
    var offset = (
        Pair(sums[0], sums[1]) * (m & 63).cast[DType.float32]()
        + Pair(sums[2], sums[3]) * mn
    ).reduce_add()
    return dm[0] * dot - dm[1] * offset


@always_inline
def six(w: Bytes, half: Int, col: Int, sums: Four, a: V, b: V, c: V, d: V) -> Float32:
    var words = w.unsafe_bitcast[UInt16]()
    var high = words.unsafe_load[width=4](64 + half * 16 + col // 2)
    var q = words.unsafe_load[width=4](half * 32 + col // 2)
    var r = words.unsafe_load[width=4](half * 32 + 16 + col // 2)
    var sc = w.unsafe_bitcast[Int8]().unsafe_offset(192 + half * 8 + col // 16)
    var dot = Four(
        masked(a, (q & 3855) | ((high & 771) << 4), 63),
        masked(b, (r & 3855) | ((high & 3084) << 2), 63),
        masked(c, (q >> 4) & 3855 | (high & 12336), 63),
        masked(d, (r >> 4) & 3855 | ((high & 49344) >> 2), 63),
    )
    var scales = Four(0)
    comptime for k in range(4):
        scales[k] = Float32(sc.unsafe_load(2 * k))
    return Float32(w.unsafe_bitcast[Float16]().unsafe_load(104)) * (
        (dot - sums * 32) * scales
    ).reduce_add()


@always_inline
def matvec[bits: Int, blocks: Int, rows: Int, group: Int, add: Bool](
    w: Bytes, x: Floats, residual: Floats, y: Out
):
    # Eight lanes consume one superblock. 16 lanes cover ten superblocks
    # without a tail, 32 cover the 16- and 36-block matrices.
    comptime size = 144 if bits == 4 else (176 if bits == 5 else 210)
    var lane = global_idx.x % group
    var row = (global_idx.x // group) * rows
    var pair = (lane >> 2) & 1
    var col = (lane & 3) * 8
    var acc = SIMD[DType.float32, rows](0)
    for i in range(lane // 8, blocks, group // 8):
        var addr = i * 256 + pair * (128 if bits == 6 else 64) + col
        var a = x.unsafe_load[width=8](addr)
        var b = x.unsafe_load[width=8](addr + 32)
        var c = x.unsafe_load[width=8](addr + (64 if bits == 6 else 128))
        var d = x.unsafe_load[width=8](addr + (96 if bits == 6 else 160))
        var sums = Four(a.reduce_add(), b.reduce_add(), c.reduce_add(), d.reduce_add())
        comptime for r in range(rows):
            var p = w.unsafe_offset(((row + r) * blocks + i) * size)
            comptime if bits == 4:
                acc[r] += project[8, True](p, pair, col, sums, a, b, c, d)
            elif bits == 5:
                acc[r] += five(p, pair, col, sums, a, b, c, d)
            else:
                acc[r] += six(p, pair, col, sums, a, b, c, d)
    comptime for j in range(rows):
        var total = acc[j]
        comptime if group == 16:
            var first = (global_idx.x & 16) == 0
            var lo = warp.sum(total if first else Float32(0))
            var hi = warp.sum(Float32(0) if first else total)
            total = lo if first else hi
        else:
            total = warp.sum(total)
        if lane == 0:
            comptime if add:
                total += residual.unsafe_load(row + j)
            y.unsafe_store(row + j, total)
