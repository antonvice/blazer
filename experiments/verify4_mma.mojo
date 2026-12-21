"""Q6_K verification using FP32 Apple matrix instructions and split K."""
from max.gpu import global_idx
from max.gpu.host import DeviceContext
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier
from std.ffi import external_call
from std.memory import stack_allocation
from q6_air import Bytes, Input, Output, columns, vocab, blocks

comptime Fragment = SIMD[DType.float32, 64]
comptime Pair = SIMD[DType.float32, 2]


@always_inline
def step(a0: Float32, a1: Float32, b0: Float32, b1: Float32, acc: Pair) -> Pair:
    var a = Fragment(0)
    var b = Fragment(0)
    var c = Fragment(0)
    a[0] = a0
    a[1] = a1
    b[0] = b0
    b[1] = b1
    c[0] = acc[0]
    c[1] = acc[1]
    var d = external_call[
        "air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f32.v64f32.v64f32",
        Fragment,
    ](a, b, c)
    return Pair(d[0], d[1])


@always_inline
def project_mma[tiles: Int](w: Bytes, x: Input, y: Output):
    # Four SIMD groups split 20 half-blocks evenly. Each lane loads 8
    # shared high bytes once for 32 weights, covering both nibble halves.
    var tid = global_idx.x & 127
    var lane = tid & 31
    var sg = tid >> 5
    var fm = ((lane >> 2) & 4) + ((lane >> 1) & 3)
    var fc = ((lane >> 1) & 4) + ((lane & 1) << 1)
    var row = (global_idx.x >> 7) * (8 * tiles)
    var sums = SIMD[DType.float32, 2 * tiles](0)
    var reduction = stack_allocation[
        4 * tiles * 32, Float32, address_space=AddressSpace.SHARED
    ]()
    for k in range(sg, blocks * 2, 4):
        var half = k & 1
        # At each MMA step a pair of adjacent A columns comes from
        # subgroups spaced by 32. B rows follow the identical permutation.
        var column = (fm >> 1) * 8 + (fm & 1) * 32
        var p = (fc & 3) * columns + k * 128 + column
        var x0 = x.unsafe_load[width=8](p)
        var x1 = x.unsafe_load[width=8](p + columns)
        var x2 = x.unsafe_load[width=8](p + 64)
        var x3 = x.unsafe_load[width=8](p + 64 + columns)
        comptime for t in range(tiles):
            var q = w.unsafe_offset(((row + fm + 8 * t) * blocks + (k >> 1)) * 210)
            var d = Float32(q.unsafe_bitcast[Float16]().unsafe_load(104))
            var lo0 = q.unsafe_load[width=8](half * 64 + fc * 4)
            var lo1 = q.unsafe_load[width=8](half * 64 + fc * 4 + 32)
            var hi = q.unsafe_load[width=8](128 + half * 32 + fc * 4)
            var sc = q.unsafe_bitcast[Int8]().unsafe_offset(192 + half * 8 + (fc >> 2))
            var acc = Pair(sums[2 * t], sums[2 * t + 1])
            comptime for h in range(2):
                var a = (lo0 & 15) if h == 0 else lo0 >> 4
                var b = (lo1 & 15) if h == 0 else lo1 >> 4
                a |= ((hi >> SIMD[DType.uint8, 8](UInt8(4 * h))) & 3) << 4
                b |= ((hi >> SIMD[DType.uint8, 8](UInt8(4 * h + 2))) & 3) << 4
                var u = (a.cast[DType.float32]() - 32) * (d * Float32(sc.unsafe_load(4 * h)))
                var v = (b.cast[DType.float32]() - 32) * (d * Float32(sc.unsafe_load(4 * h + 2)))
                comptime for i in range(8):
                    acc = step(u[i], v[i], x0[i] if h == 0 else x2[i],
                               x1[i] if h == 0 else x3[i], acc)
            sums[2 * t] = acc[0]
            sums[2 * t + 1] = acc[1]
    # Only four of the eight matrix columns are live. Compress them before
    # the threadgroup reduction. Every lane reaches the barrier.
    if fc < 4:
        comptime for t in range(tiles):
            reduction.unsafe_store((sg * tiles + t) * 32 + fm * 4 + fc,
                                   Pair(sums[2 * t], sums[2 * t + 1]))
    barrier()
    if tid < tiles * 16:
        var col = (tid & 1) * 2
        var total = Pair(0)
        comptime for g in range(4):
            total += reduction.unsafe_load[width=2](g * tiles * 32 + tid * 2)
        y.unsafe_store(col * vocab + row + (tid >> 1), total[0])
        y.unsafe_store((col + 1) * vocab + row + (tid >> 1), total[1])


def mma1(w: Bytes, x: Input, y: Output):
    project_mma[1](w, x, y)


def mma2(w: Bytes, x: Input, y: Output):
    project_mma[2](w, x, y)


def mma4(w: Bytes, x: Input, y: Output):
    project_mma[4](w, x, y)


def main() raises:
    var ctx = DeviceContext()
    _ = ctx.compile_function[mma1]()
    _ = ctx.compile_function[mma2]()
    _ = ctx.compile_function[mma4]()
