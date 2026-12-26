"""Causal Qwen3.5 attention on the blocked BF16 cache, Apple M4."""
from affine_mma import mixed
from affine_long import product, PV
from affine import BF, In, Out
from max.gpu import global_idx
from max.gpu.host import DeviceContext
from max.gpu.primitives import warp
from std.ffi import external_call
from std.math import exp
from verify4_mma import step, Pair


@always_inline
def power(x: Float32) -> Float32:
    return external_call["air.fast_exp2.f32", Float32](x)


@always_inline
def online[striped: Bool, native: Bool = False, cache: Bool = False](q: In, kv: BF, y: Out, offset: Int32, length: Int32, parts: Int):
    # Each lane owns two columns from an 8x8 Apple matrix. The four
    # lanes for one query differ only in bits 0 and 3.
    var lane = global_idx.x & 31
    var r = ((lane >> 2) & 4) + ((lane >> 1) & 3)
    var c = ((lane >> 1) & 4) + ((lane & 1) << 1)
    var h = (global_idx.x >> 5) & 15
    var tile = (global_idx.x >> 9) * 8
    var part = global_idx.z
    comptime if striped:
        h = ((global_idx.x >> 5) & 3) + global_idx.y * 4
        tile = (global_idx.x >> 7) * 8
    var row = min(tile + r, Int(length) - 1)
    var valid = Int(offset) + row
    var end = Int(offset) + min(tile + 8, Int(length))
    var start = row * 4096 + h * 256 + c
    var acc = SIMD[DType.float32, 64](0)
    var peak = Float32(-1e30)
    var den = Float32(0)
    var lo = 0
    comptime if striped:
        # Split the old history on cache block boundaries. Each query
        # gets a nonempty strip, even on a partial final query tile.
        var blocks = Int(offset) >> 5
        lo = (part * blocks // parts) << 5
        if part + 1 < parts:
            end = ((part + 1) * blocks // parts) << 5
    # appendKV has already rounded the query, so packing it is lossless.
    var query = SIMD[DType.bfloat16, 64](0)
    comptime if cache:
        comptime for d in range(32):
            var pair = q.unsafe_load[width=2](start+8*d).cast[DType.bfloat16]()
            query[2*d], query[2*d+1] = pair[0], pair[1]
    for key in range(lo, end, 32):
        var base = ((key >> 5) * 4 + (h >> 2)) * 16384
        var scores = SIMD[DType.float32, 8](0)
        comptime if cache:
            comptime for d in range(32):
                var x = SIMD[DType.bfloat16, 2](query[2*d], query[2*d+1])
                comptime for j in range(4):
                    var k = kv.unsafe_load[width=2](base+(d*8+r)*32+8*j+c)
                    var u = mixed[DType.bfloat16](x, k, Pair(scores[2*j], scores[2*j+1]))
                    scores[2*j], scores[2*j+1] = u[0], u[1]
        else:
            for d in range(0, 256, 8):
                var a = q.unsafe_load[width=2](start+d)
                comptime for j in range(4):
                    var b = kv.unsafe_load[width=2](base+(d+r)*32+8*j+c)
                    var v = Pair(scores[2*j], scores[2*j+1])
                    comptime if native:
                        v = mixed[DType.float32](a, b, v)
                    else:
                        v = step(a[0], a[1], Float32(b[0]), Float32(b[1]), v)
                    scores[2*j] = v[0]
                    scores[2*j+1] = v[1]
        var top = peak
        comptime for j in range(8):
            var value = scores[j] * Float32(1.44269504089 / 16)
            scores[j] = value if key + 8*(j//2) + c + j%2 <= valid else Float32(-1e30)
            top = max(top, scores[j])
        top = max(top, warp.shuffle_xor(top, UInt32(1)))
        top = max(top, warp.shuffle_xor(top, UInt32(8)))
        var scale = power(peak-top)
        peak = top
        comptime for j in range(8):
            scores[j] = power(scores[j]-peak)
        var total = scores.reduce_add()
        total += warp.shuffle_xor(total, UInt32(1))
        total += warp.shuffle_xor(total, UInt32(8))
        den = den * scale + total
        comptime for d in range(32):
            var o = Pair(acc[2*d], acc[2*d+1]) * scale
            comptime for j in range(4):
                var v = kv.unsafe_load[width=2](base+8192+(8*j+r)*256+8*d+c)
                comptime if native:
                    o = mixed[DType.float32](Pair(scores[2*j], scores[2*j+1]), v, o)
                else:
                    o = step(scores[2*j], scores[2*j+1], Float32(v[0]), Float32(v[1]), o)
            acc[2*d] = o[0]
            acc[2*d+1] = o[1]
    if tile+r < Int(length):
        comptime if striped:
            var dst = (part * Int(length) * 16 + row*16 + h)*260
            if c == 0:
                y.unsafe_store(dst+256, Pair(peak, den))
            comptime for d in range(32):
                y.unsafe_store(dst+c+8*d, Pair(acc[2*d], acc[2*d+1]))
        else:
            comptime for d in range(32):
                y.unsafe_store(start+8*d, Pair(acc[2*d], acc[2*d+1]) / den)


def flash(q: In, kv: BF, y: Out, offset: Int32, length: Int32):
    online[False](q, kv, y, offset, length, 1)


def strip(q: In, kv: BF, y: Out, offset: Int32, length: Int32, parts: Int32):
    online[True](q, kv, y, offset, length, Int(parts))


def nativeStrip(q: In, kv: BF, y: Out, offset: Int32, length: Int32, parts: Int32):
    online[True, True](q, kv, y, offset, length, Int(parts))


def cachedStrip(q: In, kv: BF, y: Out, offset: Int32, length: Int32, parts: Int32):
    online[True, True, True](q, kv, y, offset, length, Int(parts))


@always_inline
def reduce_strips(x: In, rows: Int32, parts: Int32) -> SIMD[DType.float32, 8]:
    var row = global_idx.x >> 5
    var col = (global_idx.x & 31) * 8
    var acc = SIMD[DType.float32, 8](0)
    var peak = Float32(-1e30)
    var den = Float32(0)
    for part in range(Int(parts)):
        var src = (part * Int(rows) + row)*260
        var pair = x.unsafe_load[width=2](src+256)
        var top = max(peak, pair[0])
        var a = power(peak-top)
        var b = power(pair[0]-top)
        acc = a * acc + b * x.unsafe_load[width=8](src+col)
        den = a * den + b * pair[1]
        peak = top
    return acc / den


def finish(x: In, y: Out, rows: Int32, parts: Int32):
    y.unsafe_store(global_idx.x*8, reduce_strips(x, rows, parts))


def finishGate(x: In, p: In, y: Out, rows: Int32, parts: Int32):
    var ix = global_idx.x*8
    var gate = p.unsafe_load[width=8](ix//4096*10240 + 6144 + ix%4096)
    gate = gate.cast[DType.bfloat16]().cast[DType.float32]()
    var z = reduce_strips(x, rows, parts) / (1 + exp(-gate))
    y.unsafe_store(ix,z.cast[DType.bfloat16]().cast[DType.float32]())


def split(x: In, kv: BF, y: Out, width: Int32, m: Int32, parts: Int32):
    product[PV, True](x, kv, y, Int(width), 256, Int(m), Int(parts))


def merge(x: In, y: Out, n: Int32, parts: Int32):
    var index = global_idx.x * 4
    var acc = SIMD[DType.float32, 4](0)
    for i in range(Int(parts)):
        acc += x.unsafe_load[width=4](i * Int(n) + index)
    y.unsafe_store(index, acc)


def main() raises:
    var ctx = DeviceContext()
    _ = ctx.compile_function[flash]()
    _ = ctx.compile_function[split]()
    _ = ctx.compile_function[merge]()
    _ = ctx.compile_function[strip]()
    _ = ctx.compile_function[finish]()
    _ = ctx.compile_function[finishGate]()
    _ = ctx.compile_function[nativeStrip]()
    _ = ctx.compile_function[cachedStrip]()
