"""4-bit prefill: stage both operands as padded BF16 panels, accumulate in FP32."""
from max.gpu import global_idx
from max.gpu.host import DeviceContext
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier
from std.memory import stack_allocation
from affine_mma import mixed
from affine import Words, BF, In, Out
from verify4_mma import Pair, step


@always_inline
def panel[rows: Int, tokens: Int, native: Bool = False, wide: Bool = False, swap: Bool = False](w: Words, s: BF, b: BF, x: In, y: Out,
                                 cols: Int32, channels: Int32, count: Int32):
    # Two by two SIMD groups share two 32-column panels. Offset each row
    # by 16 extra bytes so consecutive fragment rows use different banks.
    comptime width = 64 if wide else 32
    comptime pitch = width + 8
    comptime plane = (rows + tokens)*16*pitch
    var tile = stack_allocation[2*plane, BFloat16, address_space=AddressSpace.SHARED]()
    var tid = global_idx.x & 127
    var lane = tid & 31
    var r = ((lane >> 2) & 4) + ((lane >> 1) & 3)
    var c = ((lane >> 1) & 4) + ((lane & 1) << 1)
    var row = (global_idx.x >> 7) * (16*rows)
    var token = global_idx.y * (16*tokens)
    comptime if swap:
        row = global_idx.y * (16*rows)
        token = (global_idx.x >> 7) * (16*tokens)
    var rr = (tid >> 6)*8*rows + r
    var tt = ((tid >> 5) & 1)*8*tokens + c
    comptime step_rows = 16 if wide else 32
    var local = tid // (width//8)
    var col = (tid % (width//8))*8
    var k = Int(cols)
    var m = Int(count)
    var acc = SIMD[DType.float32, 2*rows*tokens](0)
    for g in range(k // width):
        var base = (g & 1)*plane
        var xt = base + 16*rows*pitch
        var src = g*width + col
        comptime for t in range(tokens*16//step_rows):
            var a = min(token+local+step_rows*t,m-1)*k + src
            tile.unsafe_store(xt+(local+step_rows*t)*pitch+col, x.unsafe_load[width=8](a).cast[DType.bfloat16]())
        comptime for u in range(rows*16//step_rows):
            var p = (row+local+step_rows*u)*k + src
            var word = w.unsafe_load(p >> 3)
            var scale = Float32(s.unsafe_load(p >> 6))
            var bias = Float32(b.unsafe_load(p >> 6))
            var decoded = SIMD[DType.bfloat16,8](0)
            comptime for j in range(8):
                decoded[j] = BFloat16(Float32((word >> UInt32(j*4)) & 15)*scale + bias)
            tile.unsafe_store(base+(local+step_rows*u)*pitch+col,decoded)
        barrier()
        comptime for h in range(width//8):
            comptime for u in range(rows):
                var v = tile.unsafe_load[width=2](base+(rr+8*u)*pitch+8*h+c)
                comptime for t in range(tokens):
                    var i = xt+(tt+8*t)*pitch+8*h+r
                    comptime j = 2*(u*tokens+t)
                    var a = SIMD[DType.bfloat16, 2](tile.unsafe_load(i), tile.unsafe_load(i+pitch))
                    var p = Pair(acc[j],acc[j+1])
                    comptime if native:
                        p = mixed[DType.bfloat16](v, a, p)
                    else:
                        p = step(Float32(v[0]), Float32(v[1]), Float32(a[0]), Float32(a[1]), p)
                    acc[j] = p[0]
                    acc[j+1] = p[1]
    comptime for t in range(tokens):
        comptime for j in range(2):
            var pos = token+tt+8*t+j
            if pos < m:
                comptime for u in range(rows):
                    y.unsafe_store(pos*Int(channels)+row+rr+8*u, Float32(BFloat16(acc[2*(u*tokens+t)+j])))


def small(w: Words,s: BF,b: BF,x: In,y: Out,k: Int32,n: Int32,m: Int32):
    panel[2,2](w,s,b,x,y,k,n,m)


def tall(w: Words,s: BF,b: BF,x: In,y: Out,k: Int32,n: Int32,m: Int32):
    panel[4,2](w,s,b,x,y,k,n,m)


def deep(w: Words,s: BF,b: BF,x: In,y: Out,k: Int32,n: Int32,m: Int32):
    panel[2,4](w,s,b,x,y,k,n,m)


def square(w: Words,s: BF,b: BF,x: In,y: Out,k: Int32,n: Int32,m: Int32):
    panel[4,4](w,s,b,x,y,k,n,m)


def nativeTall(w: Words,s: BF,b: BF,x: In,y: Out,k: Int32,n: Int32,m: Int32):
    panel[4,2,True](w,s,b,x,y,k,n,m)


def main() raises:
    var ctx = DeviceContext()
    _ = ctx.compile_function[small]()
    _ = ctx.compile_function[tall]()
    _ = ctx.compile_function[deep]()
    _ = ctx.compile_function[square]()
    _ = ctx.compile_function[nativeTall]()
