"""Bounded, causal prompt tiles for Qwen3.5 on Apple GPUs."""
from affine import BF, In, Out, Words
from affine_tile import project
from max.gpu import global_idx
from max.gpu.host import DeviceContext
from verify4_mma import step, Pair


def wide(w: Words, s: BF, b: BF, x: In, y: Out, k: Int32, n: Int32, m: Int32):
    project[4, 4, 4, True](w, s, b, x, y, k, n, m)


# The same 32x32 SIMD-group product serves QK, probability @ V and BF16
# draft prefill. K is transposed when appended. V stays in position order.
comptime QK = 0
comptime PV = 1
comptime DRAFT = 2


@always_inline
def product[mode: Int, split: Bool = False](x: In, w: BF, y: Out, k: Int, n: Int, m: Int, parts: Int = 1):
    var lane = global_idx.x & 31
    var r = ((lane >> 2) & 4) + ((lane >> 1) & 3)
    var c = ((lane >> 1) & 4) + ((lane & 1) << 1)
    var row = global_idx.y * 32 + r
    var col = (global_idx.x >> 5) * 32
    var head = global_idx.z
    var part = 0
    var lo = 0
    var hi = k
    comptime if split:
        part = global_idx.z >> 4
        head = head & 15
        lo = ((k >> 5) * part // parts) * 32
        hi = ((k >> 5) * (part + 1) // parts) * 32
    comptime heads = 1 if mode == DRAFT else 16
    var acc = SIMD[DType.float32, 32](0)
    for i in range(lo, hi, 8):
        var a = SIMD[DType.float32, 8](0)
        var b = SIMD[DType.float32, 8](0)
        comptime for t in range(4):
            var j = (min(m - 1, row + 8*t)*heads + head)*k + i + c
            var u = x.unsafe_load[width=2](j)
            a[2*t] = u[0]
            a[2*t+1] = u[1]
            comptime if mode == DRAFT:
                var ix = (col + 8*t + c)*k + i + r
                b[2*t] = Float32(w.unsafe_load(ix))
                b[2*t+1] = Float32(w.unsafe_load(ix+k))
            else:
                var ix: Int
                comptime if mode == QK:
                    ix = ((col >> 5)*4 + (head >> 2))*16384 + (i+r)*32 + 8*t + c
                else:
                    ix = ((i >> 5)*4 + (head >> 2))*16384 + 8192 + ((i & 31)+r)*256 + col + 8*t + c
                var v = w.unsafe_load[width=2](ix)
                b[2*t] = Float32(v[0])
                b[2*t+1] = Float32(v[1])
        comptime for t in range(4):
            comptime for z in range(4):
                comptime j = 8*t + 2*z
                var p = step(a[2*t], a[2*t+1], b[2*z], b[2*z+1], Pair(acc[j], acc[j+1]))
                acc[j] = p[0]
                acc[j+1] = p[1]
    comptime for t in range(4):
        if row + 8*t < m:
            var off = ((row + 8*t + part*m)*heads + head)*n + col + c
            comptime for z in range(4):
                var p = Pair(acc[t*8+z*2], acc[t*8+z*2+1])
                comptime if mode == DRAFT:
                    p = p.cast[DType.bfloat16]().cast[DType.float32]()
                y.unsafe_store(off+8*z, p)


def scores(q: In, kv: BF, y: Out, width: Int32, m: Int32):
    product[QK](q, kv, y, 256, Int(width), Int(m))


def values(x: In, kv: BF, y: Out, width: Int32, m: Int32):
    product[PV](x, kv, y, Int(width), 256, Int(m))


def prime(w: BF, x: In, y: Out, k: Int32, n: Int32, m: Int32):
    product[DRAFT](x, w, y, Int(k), Int(n), Int(m))


def main() raises:
    var ctx = DeviceContext()
    _ = ctx.compile_function[wide]()
    _ = ctx.compile_function[scores]()
    _ = ctx.compile_function[values]()
    _ = ctx.compile_function[prime]()
