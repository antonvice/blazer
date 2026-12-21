"""Qwen3.5 batch-one speculative decode on Apple Silicon."""
from affine import BF, In, Out, Words
from max.gpu import global_idx
from max.gpu.host import DeviceContext
from std.ffi import external_call


def verify2(w: Words, s: BF, b: BF, x: In, y: Out, cols: Int32, channels: Int32):
    # One Q4 group-64 weight stream, two independent FP32 accumulators.
    # Keep the dot/reduction order of affine.a4 for exact greedy verification.
    var lane = UInt32(global_idx.x) & 31
    var row = (UInt32(global_idx.x) >> 5) * 4
    var k = UInt32(cols)
    var lo = SIMD[DType.float32, 4](0)
    var hi = SIMD[DType.float32, 4](0)
    var c = lane << 4
    while c < k:
        var a = x.unsafe_load[width=16, alignment=16](Int(c))
        var d = x.unsafe_load[width=16, alignment=16](Int(k+c))
        var sa = a.reduce_add()
        var sd = d.reduce_add()
        comptime for i in range(16):
            comptime factor = 1.0 / Float32(1 << (4*(i%4)))
            a[i] *= factor
            d[i] *= factor
        comptime for r in range(4):
            var p = (row+UInt32(r))*k+c
            var q = w.unsafe_load[width=2, alignment=8](Int(p>>3))
            var u = Float32(0)
            var v = Float32(0)
            comptime for i in range(16):
                var word = q[i//8] >> UInt32(16*((i//4)%2))
                var code = Float32(word & UInt32(15 << (4*(i%4))))
                u += code*a[i]
                v += code*d[i]
            var scale = Float32(s.unsafe_load(Int(p>>6)))
            var bias = Float32(b.unsafe_load(Int(p>>6)))
            lo[r] += scale*u + bias*sa
            hi[r] += scale*v + bias*sd
        c += 512
    comptime for r in range(4):
        var u = external_call["air.simd_sum.f32", Float32](lo[r])
        var v = external_call["air.simd_sum.f32", Float32](hi[r])
        if lane == 0:
            y.unsafe_store(Int(row)+r, Float32(BFloat16(u)))
            y.unsafe_store(Int(channels)+Int(row)+r, Float32(BFloat16(v)))


def draft(w: BF, x: In, y: Out, cols: Int32, channels: Int32):
    # The standalone trained MTP block uses BF16, with no duplicate vocabulary.
    var lane = global_idx.x & 31
    var row = (global_idx.x >> 5) * 4
    var k = Int(cols)
    var acc = SIMD[DType.float32, 4](0)
    var c = lane * 8
    while c < k:
        var a = x.unsafe_load[width=8, alignment=16](global_idx.y*k+c)
        comptime for i in range(4):
            var v = w.unsafe_load[width=8, alignment=16]((row+i)*k+c)
            acc[i] += (a * v.cast[DType.float32]()).reduce_add()
        c += 256
    comptime for i in range(4):
        var val = external_call["air.simd_sum.f32", Float32](acc[i])
        if lane == 0:
            y.unsafe_store(global_idx.y*Int(channels)+row+i, Float32(BFloat16(val)))


def join(e: In, h: In, y: Out):
    var i = global_idx.x * 4
    var j = i + (i // 2560) * 2560
    y.unsafe_store(j, e.unsafe_load[width=4](i))
    y.unsafe_store(j+2560, h.unsafe_load[width=4](i))


def forkstate(h: In, state: In, other_h: Out, other_state: Out):
    # Preserve row one's exact convolution and delta state before row two.
    var i = global_idx.x * 4
    other_state.unsafe_store(i, state.unsafe_load[width=4](i))
    if i < 8192 * 4:
        other_h.unsafe_store(i, h.unsafe_load[width=4](i))


def main() raises:
    var ctx = DeviceContext()
    _ = ctx.compile_function[verify2]()
    _ = ctx.compile_function[draft]()
    _ = ctx.compile_function[join]()
    _ = ctx.compile_function[forkstate]()
