from max.gpu import global_idx
from max.gpu.host import DeviceContext
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier
from std.memory import stack_allocation
from affine import Words, BF, In, Out
from affine_tile import project, BFOut
from verify4_mma import step, Pair


def tile2(w: Words, s: BF, b: BF, x: In, y: Out, k: Int32, n: Int32, m: Int32):
    project[2, 2, 4](w, s, b, x, y, k, n, m)


def tile4(w: Words, s: BF, b: BF, x: In, y: Out, k: Int32, n: Int32, m: Int32):
    project[4, 2, 4](w, s, b, x, y, k, n, m)


def wide2(w: Words, s: BF, b: BF, x: In, y: Out, k: Int32, n: Int32, m: Int32):
    project[2, 4, 4](w, s, b, x, y, k, n, m)


def wide4(w: Words, s: BF, b: BF, x: In, y: Out, k: Int32, n: Int32, m: Int32):
    project[4, 4, 4](w, s, b, x, y, k, n, m)


def exact2(w: Words, s: BF, b: BF, x: In, y: Out, k: Int32, n: Int32, m: Int32):
    project[2, 2, 4, False, False](w, s, b, x, y, k, n, m)


def exact4(w: Words, s: BF, b: BF, x: In, y: Out, k: Int32, n: Int32, m: Int32):
    project[4, 2, 4, False, False](w, s, b, x, y, k, n, m)


# A 2x2 grid of SIMD groups shares *both* source tiles. Every lane unpacks
# 16 consecutive coefficients once. Pad each K row to skew the memory banks.
@always_inline
def cooperative[bits: Int](
    w: Words, scales: BF, biases: BF, x: BF, y: BFOut, cols: Int32, channels: Int32, length: Int32,
):
    comptime pitch = 72
    comptime plane = 32 * pitch
    comptime width = 32 // bits
    var buf = stack_allocation[4 * plane, BFloat16, address_space=AddressSpace.SHARED]()
    var tid = global_idx.x & 127
    var lane = tid & 31
    var fm = ((lane >> 2) & 4) + ((lane >> 1) & 3)
    var fc = ((lane >> 1) & 4) + ((lane & 1) << 1)
    var row = (global_idx.x >> 7) * 32
    var token = global_idx.y * 32
    var k = Int(cols)
    var m = Int(length)
    var rr = (tid >> 6) * 16 + fm
    var tt = ((tid >> 5) & 1) * 16 + fc
    var local = tid >> 2
    var part = (tid & 3) * 16
    var acc = SIMD[DType.float32, 8](0)
    for g in range(k >> 6):
        var base = (g & 1) * (2 * plane)
        var dst = base + local*pitch + part
        var c = g*64 + part
        var ix = (row + local) * (k >> 6) + g
        var s = Float32(scales.unsafe_load(ix))
        var b = Float32(biases.unsafe_load(ix))
        var src = min(token + local, m-1)*k + c
        comptime for h in range(2):
            buf.unsafe_store(dst + plane + 8*h, x.unsafe_load[width=8](src + 8*h))
        comptime for z in range(16 // width):
            var word = w.unsafe_load(((row + local)*k + c) // width + z)
            var decoded = SIMD[DType.bfloat16, width](0)
            comptime for j in range(width):
                var q = (word >> UInt32(j*bits)) & UInt32((1 << bits)-1)
                decoded[j] = BFloat16(Float32(q)*s + b)
            buf.unsafe_store(dst + z*width, decoded)
        barrier()
        comptime for h in range(8):
            comptime for r in range(2):
                var v = buf.unsafe_load[width=2](base + (rr+8*r)*pitch + fc + 8*h)
                comptime for t in range(2):
                    var i = base + plane + (tt + 8*t)*pitch + fm + 8*h
                    comptime p = r*4 + t*2
                    var pair = step(Float32(v[0]), Float32(v[1]), Float32(buf.unsafe_load(i)),
                                    Float32(buf.unsafe_load(i+pitch)), Pair(acc[p], acc[p+1]))
                    acc[p] = pair[0]
                    acc[p+1] = pair[1]
    comptime for t in range(2):
        comptime for j in range(2):
            var pos = token + tt + 8*t + j
            if pos < m:
                comptime for r in range(2):
                    y.unsafe_store(pos * Int(channels) + row + rr + 8*r, BFloat16(acc[4*r+2*t+j]))


def coop2(w: Words, s: BF, b: BF, x: BF, y: BFOut, k: Int32, n: Int32, m: Int32):
    cooperative[2](w, s, b, x, y, k, n, m)


def coop4(w: Words, s: BF, b: BF, x: BF, y: BFOut, k: Int32, n: Int32, m: Int32):
    cooperative[4](w, s, b, x, y, k, n, m)


def micro2(w: Words, s: BF, b: BF, x: BF, y: BFOut, k: Int32, n: Int32, m: Int32):
    project[2, 1, 4, True, True, DType.bfloat16](w, s, b, x, y, k, n, m)


def micro4(w: Words, s: BF, b: BF, x: BF, y: BFOut, k: Int32, n: Int32, m: Int32):
    project[4, 1, 4, True, True, DType.bfloat16](w, s, b, x, y, k, n, m)


def fat2(w: Words, s: BF, b: BF, x: BF, y: BFOut, k: Int32, n: Int32, m: Int32):
    project[2, 4, 4, True, True, DType.bfloat16](w, s, b, x, y, k, n, m)


def fat4(w: Words, s: BF, b: BF, x: BF, y: BFOut, k: Int32, n: Int32, m: Int32):
    project[4, 4, 4, True, True, DType.bfloat16](w, s, b, x, y, k, n, m)


def compact2(w: Words, s: BF, b: BF, x: BF, y: BFOut, k: Int32, n: Int32, m: Int32):
    project[2, 2, 2, True, True, DType.bfloat16](w, s, b, x, y, k, n, m)


def compact4(w: Words, s: BF, b: BF, x: BF, y: BFOut, k: Int32, n: Int32, m: Int32):
    project[4, 2, 2, True, True, DType.bfloat16](w, s, b, x, y, k, n, m)


def deep2(w: Words, s: BF, b: BF, x: BF, y: BFOut, k: Int32, n: Int32, m: Int32):
    project[2, 2, 8, True, True, DType.bfloat16](w, s, b, x, y, k, n, m)


def deep4(w: Words, s: BF, b: BF, x: BF, y: BFOut, k: Int32, n: Int32, m: Int32):
    project[4, 2, 8, True, True, DType.bfloat16](w, s, b, x, y, k, n, m)


def native2(w: Words, s: BF, b: BF, x: BF, y: BFOut, k: Int32, n: Int32, m: Int32):
    project[2, 2, 4, True, True, DType.bfloat16](w, s, b, x, y, k, n, m)


def native4(w: Words, s: BF, b: BF, x: BF, y: BFOut, k: Int32, n: Int32, m: Int32):
    project[4, 2, 4, True, True, DType.bfloat16](w, s, b, x, y, k, n, m)


def main() raises:
    var ctx = DeviceContext()
    _ = ctx.compile_function[tile2]()
    _ = ctx.compile_function[tile4]()
    _ = ctx.compile_function[wide2]()
    _ = ctx.compile_function[wide4]()
    _ = ctx.compile_function[exact2]()
    _ = ctx.compile_function[exact4]()
    _ = ctx.compile_function[coop2]()
    _ = ctx.compile_function[coop4]()
    _ = ctx.compile_function[micro2]()
    _ = ctx.compile_function[micro4]()
    _ = ctx.compile_function[fat2]()
    _ = ctx.compile_function[fat4]()
    _ = ctx.compile_function[compact2]()
    _ = ctx.compile_function[compact4]()
    _ = ctx.compile_function[deep2]()
    _ = ctx.compile_function[deep4]()
    _ = ctx.compile_function[native2]()
    _ = ctx.compile_function[native4]()
