"""Each SIMD group owns four independent Gated DeltaNet state rows through the prompt."""
from max.gpu import global_idx
from max.gpu.host import DeviceContext
from std.ffi import external_call
from qtip import F, Out

comptime Vec = SIMD[DType.float32, 4]


@always_inline
def project(x: Vec, w: Vec) -> Float32:
    var value = external_call["air.dot.v4f32", Float32](x, w)
    return external_call["air.simd_sum.f32", Float32](value)


def scan(p: F, state: Out, dst: Out, count: Int32):
    comptime rows = 4
    var i = global_idx.x
    var row = (i >> 5) * rows
    var head = row >> 7
    var lane = i & 31
    var off = row * 128 + lane * 4
    var acc = SIMD[DType.float32, 4 * rows](0)
    comptime for j in range(rows):
        var r = state.unsafe_load[width=4, alignment=4](off + j * 128)
        comptime for z in range(4):
            acc[4 * j + z] = r[z]
    for u in range(Int(count)):
        var base = u * 12352
        var addr = base + (head >> 1) * 128 + lane * 4
        var q = p.unsafe_load[width=4, alignment=4](addr)
        var k = p.unsafe_load[width=4, alignment=4](addr + 2048)
        var decay = p.unsafe_load(base + 12320 + head)
        var beta = p.unsafe_load(base + 12288 + head)
        var v = p.unsafe_load[width=rows, alignment=rows](base + 4096 + row)
        var result = SIMD[DType.float32, rows](0)
        comptime for j in range(rows):
            var r = Vec(0)
            comptime for z in range(4):
                r[z] = acc[4 * j + z]
            r *= decay
            var diff = beta * (v[j] - project(r, k))
            r = external_call["air.fma.v4f32", Vec](k, Vec(diff), r)
            comptime for z in range(4):
                acc[4 * j + z] = r[z]
            result[j] = project(r, q)
        if lane == 0:
            dst.unsafe_store[alignment=rows](u * 4096 + row, result)
    comptime for j in range(rows):
        var r = Vec(0)
        comptime for z in range(4):
            r[z] = acc[4 * j + z]
        state.unsafe_store[alignment=4](off + j * 128, r)


def main() raises:
    var ctx = DeviceContext()
    _ = ctx.compile_function[scan]()
