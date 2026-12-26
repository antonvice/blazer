"""Split the output channels across SIMD groups so every V load serves 32 queries."""
from affine import BF, In, Out
from affine_flash import power
from affine_mma import mixed
from verify4_mma import Pair
from max.gpu import global_idx
from max.gpu.host import DeviceContext
from max.gpu.memory import AddressSpace
from max.gpu.primitives import warp
from max.gpu.sync import barrier
from std.memory import stack_allocation


@always_inline
def share[transpose: Bool, groups: Int](q: In, kv: BF, y: Out, offset: Int32, length: Int32, parts: Int32):
    # One 32x32 score tile per threadgroup. The two decompositions differ
    # only in whether each SIMD group owns 8 queries or 8 keys during QK.
    comptime pitch = 40
    comptime cols = 32 // groups
    comptime rows = groups // 4
    var scratch = stack_allocation[2 * 32 * pitch, Float32, address_space=AddressSpace.SHARED]()
    var lane = global_idx.x & 31
    var warp_id = (global_idx.x >> 5) % groups
    var r = ((lane >> 2) & 4) + ((lane >> 1) & 3)
    var c = ((lane >> 1) & 4) + ((lane & 1) << 1)
    var tile = global_idx.x // (32*groups) * 32
    var h = global_idx.y
    var part = global_idx.z
    var m = Int(length)
    var blocks = Int(offset) >> 5
    var lo = (part * blocks // Int(parts)) << 5
    var end = ((part+1) * blocks // Int(parts)) << 5
    if part+1 == Int(parts):
        end = Int(offset) + min(tile+32, m)
    var peak = SIMD[DType.float32, 4](-1e30)
    var den = SIMD[DType.float32, 4](0)
    var acc = SIMD[DType.float32, 8*cols](0)
    var qrow = tile + r + (warp_id//rows)*8
    var kcol = c + (warp_id%rows)*(32//rows)
    comptime if transpose:
        qrow = tile + r + (warp_id%rows)*(32//rows)
        kcol = c + (warp_id//rows)*8
    for key in range(lo,end,32):
        var plane = ((key >> 5) & 1) * (32*pitch)
        var base = ((key >> 5)*4 + (h >> 2))*16384
        var s = SIMD[DType.float32, cols](0)
        for d in range(0,256,8):
            comptime if transpose:
                var k = kv.unsafe_load[width=2](base+(d+r)*32+kcol)
                comptime for j in range(cols//2):
                    var a = q.unsafe_load[width=2](min(m-1,qrow+8*j)*4096+h*256+d+c)
                    var u = mixed[DType.float32](a,k,Pair(s[2*j],s[2*j+1]))
                    s[2*j], s[2*j+1] = u[0], u[1]
            else:
                var a = q.unsafe_load[width=2](min(m-1,qrow)*4096+h*256+d+c)
                comptime for j in range(cols//2):
                    var k = kv.unsafe_load[width=2](base+(d+r)*32+kcol+8*j)
                    var u = mixed[DType.float32](a,k,Pair(s[2*j],s[2*j+1]))
                    s[2*j], s[2*j+1] = u[0], u[1]
        comptime for j in range(cols//2):
            comptime stride = pitch if transpose else 1
            scratch.unsafe_store(plane+(qrow-tile)*pitch+kcol+8*j*stride, Pair(s[2*j],s[2*j+1]))
        barrier()
        # All SIMD groups now own the same 32 queries and different V columns.
        var p = SIMD[DType.float32,32](0)
        comptime for i in range(4):
            var top = peak[i]
            var last = Int(offset) + min(m-1,tile+r+8*i)
            comptime for j in range(4):
                var pair = scratch.unsafe_load[width=2](plane+(r+8*i)*pitch+8*j+c)
                comptime for b in range(2):
                    comptime ix = i*8+2*j+b
                    p[ix] = pair[b]*Float32(1.44269504089/16) if key+8*j+c+b<=last else Float32(-1e30)
                    top = max(top,p[ix])
            top = max(top,warp.shuffle_xor(top,UInt32(1)))
            top = max(top,warp.shuffle_xor(top,UInt32(8)))
            var scale = power(peak[i]-top)
            peak[i] = top
            var total = Float32(0)
            comptime for j in range(8):
                p[i*8+j] = power(p[i*8+j]-top)
                total += p[i*8+j]
            total += warp.shuffle_xor(total,UInt32(1))
            total += warp.shuffle_xor(total,UInt32(8))
            den[i] = den[i]*scale + total
            comptime for d in range(2*cols):
                acc[i*2*cols+d] *= scale
        comptime for d in range(cols):
            comptime for j in range(4):
                var v = kv.unsafe_load[width=2](base+8192+(8*j+r)*256+(warp_id*cols+d)*8+c)
                comptime for i in range(4):
                    comptime a = i*2*cols+2*d
                    var u = mixed[DType.float32](Pair(p[i*8+2*j],p[i*8+2*j+1]),v,Pair(acc[a],acc[a+1]))
                    acc[a],acc[a+1] = u[0],u[1]
    comptime for i in range(4):
        var row = tile+r+8*i
        if row < m:
            var dst = (part*m*16+row*16+h)*260
            if c==0 and warp_id==0:
                y.unsafe_store(dst+256,Pair(peak[i],den[i]))
            comptime for d in range(cols):
                comptime a = i*2*cols+2*d
                y.unsafe_store(dst+(warp_id*cols+d)*8+c,Pair(acc[a],acc[a+1]))


def shareV(q: In, kv: BF, y: Out, offset: Int32, length: Int32, parts: Int32):
    share[False,4](q,kv,y,offset,length,parts)


def shareKV(q: In, kv: BF, y: Out, offset: Int32, length: Int32, parts: Int32):
    share[True,4](q,kv,y,offset,length,parts)


def shareEight(q: In, kv: BF, y: Out, offset: Int32, length: Int32, parts: Int32):
    share[True,8](q,kv,y,offset,length,parts)


def main() raises:
    var ctx = DeviceContext()
    _ = ctx.compile_function[shareV]()
    _ = ctx.compile_function[shareKV]()
    _ = ctx.compile_function[shareEight]()
