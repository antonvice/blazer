"""Batch-one group-64 affine Q4. Each SIMD group streams several output rows."""
from affine import Words, BF, In, Out
from max.gpu import global_idx
from max.gpu.host import DeviceContext
from std.ffi import external_call
from std.memory import bitcast


@always_inline
def gemv[rows: Int, gate: Bool, residual: Bool, half: Bool](
    w: Words, scales: BF, biases: BF, x: In, y: Out, table: BF, cols: Int32,
):
    comptime assert not (gate and residual)
    comptime outputs = rows // 2 if gate else rows
    var lane = UInt32(global_idx.x) & 31
    var row = (UInt32(global_idx.x) >> 5) * UInt32(outputs)
    var k = UInt32(cols)
    var sums = SIMD[DType.float32, rows](0)
    var c = lane * 16
    while c < k:
        var a = x.unsafe_load[width=16, alignment=16](Int(c))
        var total = a.reduce_add()
        comptime if not half:
            comptime for j in range(16):
                a[j] *= 1.0 / Float32(1 << (4 * (j % 4)))
        comptime for j in range(rows):
            # The graph stores all up rows, then all gate rows.
            comptime offset = j % outputs + (j // outputs) * 9216
            var p = (row + UInt32(offset)) * k + c
            var packed = w.unsafe_load[width=2, alignment=8](Int(p >> 3))
            var scale = Float32(scales.unsafe_load(Int(p >> 6)))
            var bias = Float32(biases.unsafe_load(Int(p >> 6)))
            var dot = Float32(0)
            comptime if half:
                # Two exact half values per word. Preserve the FP32 dot order.
                var unpacked = SIMD[DType.float32, 16](0)
                comptime for z in range(4):
                    var v = ((packed >> UInt32(4*z)) & 0x000f000f) | 0x64006400
                    var pair = bitcast[DType.float16, 4](v) - 1024
                    comptime for i in range(4):
                        unpacked[i*4+z] = Float32(pair[i])
                comptime for i in range(16):
                    dot += a[i] * unpacked[i]
            else:
                var words = bitcast[DType.uint16, 4](packed)
                comptime for i in range(16):
                    dot += a[i] * Float32(words[i//4] & UInt16(15 << (4*(i%4))))
            sums[j] += scale * dot + bias * total
        c += 512
    comptime for i in range(rows):
        sums[i] = external_call["air.simd_sum.f32", Float32](sums[i])
    if lane == 0:
        comptime for i in range(outputs):
            var u = BFloat16(sums[i])
            comptime if gate:
                var z = bitcast[DType.uint16](BFloat16(sums[outputs+i]))
                u *= table.unsafe_load(Int(z))
            comptime if residual:
                u = BFloat16(y.unsafe_load(Int(row)+i) + Float32(u))
            y.unsafe_store(Int(row)+i, Float32(u))


def hp8(w: Words, s: BF, b: BF, x: In, y: Out, lut: BF, k: Int32):
    gemv[8, False, False, True](w, s, b, x, y, lut, k)


def hg4(w: Words, s: BF, b: BF, x: In, y: Out, lut: BF, k: Int32):
    gemv[4, True, False, True](w, s, b, x, y, lut, k)


def hr4(w: Words, s: BF, b: BF, x: In, y: Out, lut: BF, k: Int32):
    gemv[4, False, True, True](w, s, b, x, y, lut, k)


def hr8(w: Words, s: BF, b: BF, x: In, y: Out, lut: BF, k: Int32):
    gemv[8, False, True, True](w, s, b, x, y, lut, k)


# Read the preceding greedy choice on the GPU when encoding ahead.
def embed4(w: Words, scales: BF, biases: BF, token: Words, x: Out):
    var i = global_idx.x
    var p = Int(token.unsafe_load(0)) * 2560 + i
    var code = (w.unsafe_load(p >> 3) >> UInt32((i & 7) * 4)) & 15
    var v = Float32(code) * Float32(scales.unsafe_load(p >> 6)) + Float32(biases.unsafe_load(p >> 6))
    x.unsafe_store(i, Float32(BFloat16(v)))


def main() raises:
    var ctx = DeviceContext()
    _ = ctx.compile_function[hp8]()
    _ = ctx.compile_function[hg4]()
    _ = ctx.compile_function[hr4]()
    _ = ctx.compile_function[hr8]()
    _ = ctx.compile_function[embed4]()
