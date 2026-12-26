"""Materialize 16 prompt rows at a time. Four Q heads share one K/V head."""
from affine import BF, In, Out
from affine_mma import mixed
from verify4_mma import Pair
from max.gpu import global_idx
from max.gpu.host import DeviceContext


@always_inline
def product[pv: Bool](x: In, kv: BF, y: Out, width: Int32, offset: Int32, parts: Int32):
    var lane = global_idx.x & 31
    var r = ((lane >> 2) & 4) + ((lane >> 1) & 3)
    var c = ((lane >> 1) & 4) + ((lane & 1) << 1)
    var h = global_idx.z & 3
    var part = global_idx.z >> 2
    var col = (global_idx.x >> 5)*32
    # Flatten [8 tokens, 4 heads] into the 32 rows of one SIMD product.
    var row = (global_idx.y*8+(r>>2))*16 + h*4 + (r&3)
    var n = Int(width)
    var lo = 0
    var hi = 256
    comptime if pv:
        lo = (part*(n>>5)//Int(parts))*32
        hi = ((part+1)*(n>>5)//Int(parts))*32
    var acc = SIMD[DType.float32,32](0)
    for g in range(lo,hi,32):
        comptime for u in range(4):
            var d = g+u*8
            var a = SIMD[DType.float32,8](0)
            comptime for i in range(4):
                var src = ((Int(offset)*16 + row + 32*i)*256) + d+c
                comptime if pv:
                    src = (row+32*i)*n+d+c
                var p = x.unsafe_load[width=2](src)
                a[2*i],a[2*i+1]=p[0],p[1]
            comptime for j in range(4):
                var ix = ((col>>5)*4+h)*16384+(d+r)*32+8*j+c
                comptime if pv:
                    ix = ((g>>5)*4+h)*16384+8192+(u*8+r)*256+col+8*j+c
                var w = kv.unsafe_load[width=2](ix)
                comptime for i in range(4):
                    comptime k = 8*i+2*j
                    var p = mixed[DType.float32](Pair(a[2*i],a[2*i+1]),w,Pair(acc[k],acc[k+1]))
                    acc[k],acc[k+1]=p[0],p[1]
    comptime for i in range(4):
        var dst = (row+32*i)*n+col+c
        comptime if pv:
            dst = n*256+(part*256+row+32*i)*256+col+c
        comptime for j in range(4):
            y.unsafe_store(dst+8*j,Pair(acc[8*i+2*j],acc[8*i+2*j+1]))


def groupedQ(q: In, kv: BF, y: Out, n: Int32, offset: Int32, parts: Int32):
    product[False](q,kv,y,n,offset,parts)


def groupedV(s: In, kv: BF, y: Out, n: Int32, offset: Int32, parts: Int32):
    product[True](s,kv,y,n,offset,parts)


def groupedSum(x: In, y: Out, n: Int32, offset: Int32, parts: Int32):
    var ix = global_idx.x*4
    var sum = SIMD[DType.float32,4](0)
    for i in range(Int(parts)):
        sum += x.unsafe_load[width=4](Int(n)*256+i*65536+ix)
    y.unsafe_store(Int(offset)*4096+ix,sum)


def main() raises:
    var ctx = DeviceContext()
    _ = ctx.compile_function[groupedQ]()
    _ = ctx.compile_function[groupedV]()
    _ = ctx.compile_function[groupedSum]()
