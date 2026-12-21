"""MLX affine GEMV for group 64 and K divisible by 512. Four rows share one activation tile."""
from max.gpu import global_idx
from max.gpu.host import DeviceContext
from std.ffi import external_call

comptime Words = Pointer[UInt32, ImmUntrackedOrigin]
comptime BF = Pointer[BFloat16, ImmUntrackedOrigin]
comptime In = Pointer[Float32, ImmUntrackedOrigin]
comptime Out = Pointer[Float32, MutUntrackedOrigin]


def affine[bits: Int, rows: Int](w: Words, s: BF, b: BF, x: In, y: Out, cols: Int32, n: Int32, start: Int32):
    var lane = UInt32(global_idx.x) & 31
    var r = (UInt32(global_idx.x) >> 5) * UInt32(rows)
    var k = UInt32(cols)
    var offset = (UInt32(global_idx.y) + UInt32(start)) * k
    var acc = SIMD[DType.float32, rows](0)
    # Leave each 2/4-bit code in its byte/halfword position and compensate on x once.
    comptime mask = (1 << bits) - 1
    comptime words = bits // 2
    var c = lane << 4
    while c < k:
        var a = x.unsafe_load[width=16, alignment=16](Int(offset + c))
        var total = a.reduce_add()
        comptime for j in range(16):
            a[j] *= 1.0 / Float32(1 << (bits * (j % 4)))
        comptime for j in range(rows):
            var p = (r+UInt32(j)) * k + c
            var dot = Float32(0)
            comptime for h in range(words):
                var q = w.unsafe_load(Int((p >> UInt32(5 - (bits // 2))) + UInt32(h)))
                comptime for u in range(8 // bits):
                    var v = q >> UInt32(4 * bits * u)
                    comptime for z in range(4):
                        dot += a[h * (32 // bits) + 4*u + z] * Float32(v & UInt32(mask << (bits*z)))
            acc[j] += Float32(s.unsafe_load(Int(p >> 6))) * dot + Float32(b.unsafe_load(Int(p >> 6))) * total
        c += 512
    comptime for j in range(rows):
        var v = external_call["air.simd_sum.f32", Float32](acc[j])
        if lane == 0:
            y.unsafe_store(global_idx.y * Int(n) + Int(r) + j, Float32(BFloat16(v)))


def a2(w: Words, s: BF, b: BF, x: In, y: Out, k: Int32, n: Int32, start: Int32):
    affine[2, 4](w, s, b, x, y, k, n, start)


def a4(w: Words, s: BF, b: BF, x: In, y: Out, k: Int32, n: Int32, start: Int32):
    affine[4, 4](w, s, b, x, y, k, n, start)


def main() raises:
    var ctx = DeviceContext()
    _ = ctx.compile_function[a2]()
    _ = ctx.compile_function[a4]()
