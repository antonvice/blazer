"""M4 tape-2 GEMM. Decode once per 64 rows into on-chip memory, then feed 8x8 MMA."""
from max.gpu import global_idx
from max.gpu.host import DeviceContext
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier
from std.sys.defines import is_defined
from std.ffi import external_call
from std.memory import bitcast, stack_allocation
from qtip import Codes, Input, F, Out, window
from fused_air import mma


@always_inline
def prefill[v: Int, bits: Int, tiles: Int, narrow: Bool = False](
    w: Codes, x: Input, s: F, m: F, y: Out, k: Int32, scale: Float32,
    stride: Int32, n: Int32, count: Int32, reduce: Int32, parts: Int32,
):
    # Arrange four SIMD groups as 4x1 for 24 tokens and 2x2 otherwise.
    comptime bands = 2 if narrow else 4
    comptime lanes = 4 if tiles == 3 else tiles
    comptime pitch = 40
    comptime tokens = tiles * (8 if narrow else 16)
    var stage = stack_allocation[(64 + tokens) * pitch, Float16, address_space=AddressSpace.SHARED]()
    # A second grid dimension keeps every tile of a layer in one dispatch.
    var token_start = global_idx.y * tokens if is_defined["LAYERED"]() else 0
    var id = global_idx.x
    var tid = id & 127
    var group = UInt32(id >> 7)
    var part = group & (UInt32(parts) - 1)
    var base = Int(group - part) * 64 // Int(parts)
    var r = ((tid >> 2) & 4) + ((tid >> 1) & 3) + ((tid >> 1) & 32)
    var c = ((tid >> 1) & 4) + ((tid & 1) << 1) + ((tid >> 5) & 1) * tiles * 8
    comptime if narrow:
        r = (r & 7) + ((tid >> 5) * 16)
        c &= 7
    var z = (tid & 1) * 16
    var local = tid >> 1
    var acc = SIMD[DType.float32, lanes * bands * 2](0)
    var width = UInt32(k) // UInt32(parts)
    var j = Int(part * width)
    while j < Int((part + 1) * width):
        var col = UInt32(j + z)
        var bit: UInt32
        comptime if v == 2:
            bit = (UInt32(k) - col - 16) * 3
        else:
            bit = (col >> 6) * UInt32(16 + 15 * bits) + (12 - ((col & 63) >> 2)) * UInt32(bits)
        var off = UInt32(base + local) * (UInt32(stride) >> 1) + (bit >> 4)
        var u = window[v, bits](w.unsafe_load[width=4](Int(off)), bit & 15)
        var signed = bitcast[DType.int8, 16](u) - 54
        stage.unsafe_store[alignment=16](local * pitch + z, signed.cast[DType.float16]())
        # Use complete 8- or 16-token loads and mask the last tail.
        comptime width_x = 4 if tokens <= 24 else 8 if tokens <= 48 else 16
        comptime chunk = width_x * 4
        comptime for segment in range((tokens + chunk - 1) // chunk):
            var t = tid // (32 // width_x) + segment * chunk
            if t < tokens:
                var offset = (tid * width_x) & 31
                var input = min(token_start + t, Int(count) - 1) * Int(k) + j + offset
                var a = x.unsafe_load[width=width_x, alignment=width_x](input)
                stage.unsafe_store((64 + t) * pitch + offset, a.cast[DType.float16]())
        barrier()
        comptime for step in range(4):
            var b = SIMD[DType.float16, lanes * 2](0)
            comptime for t in range(tiles * 2):
                b[t] = stage.unsafe_load((64 + c + (t // 2) * 8 + (t % 2)) * pitch + step * 8 + (r & 7))
            comptime for i in range(bands):
                var weight = stage.unsafe_load[width=2]((r + i * 8) * pitch + step * 8 + (c & 7))
                comptime for t in range(tiles):
                    comptime ix = (i * tiles + t) * 2
                    var out = mma(weight, b[t * 2], b[t * 2 + 1], acc[ix], acc[ix + 1])
                    acc[ix] = out[0]
                    acc[ix + 1] = out[1]
        barrier()
        j += 32
    comptime for i in range(bands):
        var row = base + r + i * 8
        var weight_scale = s.unsafe_load(row)
        comptime for t in range(tiles * 2):
            var token = token_start + c + (t // 2) * 8 + (t % 2)
            if token < Int(count):
                var a = m.unsafe_load(token * 2)
                var bias = m.unsafe_load(token * 2 + 1)
                var d = external_call["air.fma.f32", Float32](acc[i * tiles * 2 + t], scale, bias)
                var result = (d * a) * weight_scale if reduce != 0 else d * (weight_scale * a)
                var idx = (Int(part) * Int(count) + token) * Int(n) + row
                y.unsafe_store(idx, result if parts == 1 else acc[i * tiles * 2 + t])


def g26(w: Codes, x: Input, s: F, m: F, y: Out, k: Int32, scale: Float32,
        stride: Int32, n: Int32, count: Int32, reduce: Int32, parts: Int32):
    prefill[2, 6, 2](w, x, s, m, y, k, scale, stride, n, count, reduce, parts)


def g46(w: Codes, x: Input, s: F, m: F, y: Out, k: Int32, scale: Float32,
        stride: Int32, n: Int32, count: Int32, reduce: Int32, parts: Int32):
    prefill[4, 6, 2](w, x, s, m, y, k, scale, stride, n, count, reduce, parts)


def g47(w: Codes, x: Input, s: F, m: F, y: Out, k: Int32, scale: Float32,
        stride: Int32, n: Int32, count: Int32, reduce: Int32, parts: Int32):
    prefill[4, 7, 2](w, x, s, m, y, k, scale, stride, n, count, reduce, parts)


def g48(w: Codes, x: Input, s: F, m: F, y: Out, k: Int32, scale: Float32,
        stride: Int32, n: Int32, count: Int32, reduce: Int32, parts: Int32):
    prefill[4, 8, 2](w, x, s, m, y, k, scale, stride, n, count, reduce, parts)


def j26(w: Codes, x: Input, s: F, m: F, y: Out, k: Int32, scale: Float32,
        stride: Int32, n: Int32, count: Int32, reduce: Int32, parts: Int32):
    prefill[2, 6, 4](w, x, s, m, y, k, scale, stride, n, count, reduce, parts)


def j46(w: Codes, x: Input, s: F, m: F, y: Out, k: Int32, scale: Float32,
        stride: Int32, n: Int32, count: Int32, reduce: Int32, parts: Int32):
    prefill[4, 6, 4](w, x, s, m, y, k, scale, stride, n, count, reduce, parts)


def j47(w: Codes, x: Input, s: F, m: F, y: Out, k: Int32, scale: Float32,
        stride: Int32, n: Int32, count: Int32, reduce: Int32, parts: Int32):
    prefill[4, 7, 4](w, x, s, m, y, k, scale, stride, n, count, reduce, parts)


def j48(w: Codes, x: Input, s: F, m: F, y: Out, k: Int32, scale: Float32,
        stride: Int32, n: Int32, count: Int32, reduce: Int32, parts: Int32):
    prefill[4, 8, 4](w, x, s, m, y, k, scale, stride, n, count, reduce, parts)


def e26(w: Codes, x: Input, s: F, m: F, y: Out, k: Int32, scale: Float32,
        stride: Int32, n: Int32, count: Int32, reduce: Int32, parts: Int32):
    prefill[2, 6, 1](w, x, s, m, y, k, scale, stride, n, count, reduce, parts)


def e46(w: Codes, x: Input, s: F, m: F, y: Out, k: Int32, scale: Float32,
        stride: Int32, n: Int32, count: Int32, reduce: Int32, parts: Int32):
    prefill[4, 6, 1](w, x, s, m, y, k, scale, stride, n, count, reduce, parts)


def e47(w: Codes, x: Input, s: F, m: F, y: Out, k: Int32, scale: Float32,
        stride: Int32, n: Int32, count: Int32, reduce: Int32, parts: Int32):
    prefill[4, 7, 1](w, x, s, m, y, k, scale, stride, n, count, reduce, parts)


def e48(w: Codes, x: Input, s: F, m: F, y: Out, k: Int32, scale: Float32,
        stride: Int32, n: Int32, count: Int32, reduce: Int32, parts: Int32):
    prefill[4, 8, 1](w, x, s, m, y, k, scale, stride, n, count, reduce, parts)


def m26(w: Codes, x: Input, s: F, m: F, y: Out, k: Int32, scale: Float32,
        stride: Int32, n: Int32, count: Int32, reduce: Int32, parts: Int32):
    prefill[2, 6, 3, True](w, x, s, m, y, k, scale, stride, n, count, reduce, parts)


def m46(w: Codes, x: Input, s: F, m: F, y: Out, k: Int32, scale: Float32,
        stride: Int32, n: Int32, count: Int32, reduce: Int32, parts: Int32):
    prefill[4, 6, 3, True](w, x, s, m, y, k, scale, stride, n, count, reduce, parts)


def m47(w: Codes, x: Input, s: F, m: F, y: Out, k: Int32, scale: Float32,
        stride: Int32, n: Int32, count: Int32, reduce: Int32, parts: Int32):
    prefill[4, 7, 3, True](w, x, s, m, y, k, scale, stride, n, count, reduce, parts)


def m48(w: Codes, x: Input, s: F, m: F, y: Out, k: Int32, scale: Float32,
        stride: Int32, n: Int32, count: Int32, reduce: Int32, parts: Int32):
    prefill[4, 8, 3, True](w, x, s, m, y, k, scale, stride, n, count, reduce, parts)


def n26(w: Codes, x: Input, s: F, m: F, y: Out, k: Int32, scale: Float32,
        stride: Int32, n: Int32, count: Int32, reduce: Int32, parts: Int32):
    prefill[2, 6, 3](w, x, s, m, y, k, scale, stride, n, count, reduce, parts)


def n46(w: Codes, x: Input, s: F, m: F, y: Out, k: Int32, scale: Float32,
        stride: Int32, n: Int32, count: Int32, reduce: Int32, parts: Int32):
    prefill[4, 6, 3](w, x, s, m, y, k, scale, stride, n, count, reduce, parts)


def n47(w: Codes, x: Input, s: F, m: F, y: Out, k: Int32, scale: Float32,
        stride: Int32, n: Int32, count: Int32, reduce: Int32, parts: Int32):
    prefill[4, 7, 3](w, x, s, m, y, k, scale, stride, n, count, reduce, parts)


def n48(w: Codes, x: Input, s: F, m: F, y: Out, k: Int32, scale: Float32,
        stride: Int32, n: Int32, count: Int32, reduce: Int32, parts: Int32):
    prefill[4, 8, 3](w, x, s, m, y, k, scale, stride, n, count, reduce, parts)


def main() raises:
    var ctx = DeviceContext()
    _ = ctx.compile_function[g26]()
    _ = ctx.compile_function[g46]()
    _ = ctx.compile_function[g47]()
    _ = ctx.compile_function[g48]()
    _ = ctx.compile_function[j26]()
    _ = ctx.compile_function[j46]()
    _ = ctx.compile_function[j47]()
    _ = ctx.compile_function[j48]()
    _ = ctx.compile_function[e26]()
    _ = ctx.compile_function[e46]()
    _ = ctx.compile_function[e47]()
    _ = ctx.compile_function[e48]()
    _ = ctx.compile_function[m26]()
    _ = ctx.compile_function[m46]()
    _ = ctx.compile_function[m47]()
    _ = ctx.compile_function[m48]()
    _ = ctx.compile_function[n26]()
    _ = ctx.compile_function[n46]()
    _ = ctx.compile_function[n47]()
    _ = ctx.compile_function[n48]()
