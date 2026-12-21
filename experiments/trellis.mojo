"""Decoded QTIP levels. Keep exact integer lane sums and defer scales to the store."""
from max.gpu import global_idx
from max.gpu.host import DeviceContext
from std.ffi import external_call

comptime I8 = Pointer[Int8, ImmUntrackedOrigin]
comptime F = Pointer[Float32, ImmUntrackedOrigin]
comptime Out = Pointer[Float32, MutUntrackedOrigin]


@always_inline
def mv[rows: Int, width: Int, align: Int](w: I8, x: I8, scales: F, meta: F, y: Out, cols: Int32, level: Float32):
    var k = Int(cols)
    var lane = global_idx.x % 32
    var row = global_idx.x // 32 * rows
    var acc = SIMD[DType.float32, rows](0)
    for i in range(lane * width, k, 32 * width):
        var a = x.unsafe_load[width=width, alignment=align](i).cast[DType.float32]()
        comptime for r in range(rows):
            var b = w.unsafe_load[width=width, alignment=align]((row + r) * k + i)
            acc[r] += (a * b.cast[DType.float32]()).reduce_add()
    comptime for r in range(rows):
        var dot = external_call["air.simd_sum.f32", Float32](acc[r])
        if lane == 0:
            y.unsafe_store(row + r, (dot * level + meta.unsafe_load(1)) * scales.unsafe_load(row+r) * meta.unsafe_load())


def one(w: I8, x: I8, s: F, m: F, y: Out, k: Int32, level: Float32):
    mv[1, 16, 1](w, x, s, m, y, k, level)


def two(w: I8, x: I8, s: F, m: F, y: Out, k: Int32, level: Float32):
    mv[2, 16, 16](w, x, s, m, y, k, level)


def four(w: I8, x: I8, s: F, m: F, y: Out, k: Int32, level: Float32):
    mv[4, 8, 8](w, x, s, m, y, k, level)


def aligned(w: I8, x: I8, s: F, m: F, y: Out, k: Int32, level: Float32):
    mv[1, 16, 16](w, x, s, m, y, k, level)


def main() raises:
    var ctx = DeviceContext()
    _ = ctx.compile_function[one]()
    _ = ctx.compile_function[aligned]()
    _ = ctx.compile_function[two]()
    _ = ctx.compile_function[four]()
