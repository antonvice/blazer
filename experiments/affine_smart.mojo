"""M4 speculative decode. Keep both commit points without a state copy."""
from affine import BF, In, Out, Words
from trellis_scan import Vec, project
from max.gpu import global_idx
from max.gpu.host import DeviceContext
from std.ffi import external_call


def delta2(p: In, state: Out, second: Out, values: Out):
    # One SIMD group per output row. Match the strided reduction used in decode.
    var row = global_idx.x >> 5
    var head = row >> 7
    var lane = global_idx.x & 31
    var base = row * 128 + lane
    var s = Vec(0)
    comptime for j in range(4):
        s[j] = state.unsafe_load(base + j * 32)
    comptime for u in range(2):
        var offset = u * 12352
        var addr = offset + (head >> 1) * 128 + lane
        var q = Vec(0)
        var k = Vec(0)
        comptime for j in range(4):
            q[j] = p.unsafe_load(addr + j * 32)
            k[j] = p.unsafe_load(addr + j * 32 + 2048)
        var v = p.unsafe_load(offset + 4096 + row)
        var beta = p.unsafe_load(offset + 12288 + head)
        var decay = p.unsafe_load(offset + 12320 + head)
        var d = beta * external_call["air.fma.f32", Float32](-decay, project(s, k), v)
        var value = external_call["air.fma.f32", Float32](d, project(q, k), decay * project(s, q))
        if lane == 0:
            values.unsafe_store(u * 4096 + row, value)
        s = external_call["air.fma.v4f32", Vec](k, Vec(d), decay * s)
        comptime for j in range(4):
            comptime if u == 0:
                state.unsafe_store(base + j * 32, s[j])
            else:
                second.unsafe_store(base + j * 32, s[j])


def shortlist(w: Words, s: BF, b: BF, x: In, y: Out, ids: Words):
    # Gather only the draft rows. The target and its embedding table stay intact.
    var lane = UInt32(global_idx.x) & 31
    var row = (UInt32(global_idx.x) >> 5) * 4
    var acc = SIMD[DType.float32, 4](0)
    var c = lane << 4
    while c < 2560:
        var a = x.unsafe_load[width=16, alignment=16](Int(c))
        var total = a.reduce_add()
        comptime for i in range(16):
            a[i] *= 1.0 / Float32(1 << (4 * (i % 4)))
        comptime for j in range(4):
            var t = ids.unsafe_load(Int(row) + j)
            var pos = t * 2560 + c
            var q = w.unsafe_load[width=2, alignment=8](Int(pos >> 3))
            var dot = Float32(0)
            comptime for i in range(16):
                var word = q[i // 8] >> UInt32(16 * ((i // 4) % 2))
                dot += Float32(word & UInt32(15 << (4 * (i % 4)))) * a[i]
            acc[j] += Float32(s.unsafe_load(Int(pos >> 6))) * dot + Float32(b.unsafe_load(Int(pos >> 6))) * total
        c += 512
    comptime for j in range(4):
        var val = external_call["air.simd_sum.f32", Float32](acc[j])
        if lane == 0:
            y.unsafe_store(Int(row) + j, Float32(BFloat16(val)))


def main() raises:
    var ctx = DeviceContext()
    _ = ctx.compile_function[delta2]()
    _ = ctx.compile_function[shortlist]()
