"""M4 attention: contiguous BF16 fragments, FP32 softmax, no per-step shared tile."""
from affine import BF, In, Out
from affine_flash import power
from affine_mma import mixed
from verify4_mma import Pair
from max.gpu import global_idx
from max.gpu.host import DeviceContext
from max.gpu.primitives import warp
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier
from std.memory import stack_allocation

comptime Cache = Pointer[BFloat16, MutUntrackedOrigin]


@always_inline
def rearrange[unpack: Bool](kv: Cache, first: Int32):
    # In-place permutation of a 32x256 K or V panel. Each SIMD lane
    # reads four adjacent matrix fragments per 16-byte vector afterward.
    var tid = global_idx.x & 255
    var half = global_idx.x >> 8
    var base = (Int(first)*8+half)*8192
    var buf = stack_allocation[8192, BFloat16, address_space=AddressSpace.SHARED]()
    var lane = tid & 31
    var r = ((lane >> 2) & 4) + ((lane >> 1) & 3)
    var c = ((lane >> 1) & 4) + ((lane & 1) << 1)
    comptime for i in range(4):
        var ix = (tid+i*256)*8
        buf.unsafe_store(ix,kv.unsafe_load[width=8](base+ix))
    barrier()
    comptime for i in range(4):
        var d = (tid>>5)+8*i
        comptime for j in range(4):
            var old = (d*8+r)*32+8*j+c if (half & 1)==0 else (8*j+r)*256+8*d+c
            var new = (tid+i*256)*8+2*j
            comptime if unpack:
                kv.unsafe_store(base+old,buf.unsafe_load[width=2](new))
            else:
                kv.unsafe_store(base+new,buf.unsafe_load[width=2](old))


def packCache(kv: Cache, first: Int32):
    rearrange[False](kv,first)


def unpackCache(kv: Cache, first: Int32):
    rearrange[True](kv,first)


@always_inline
def stream[packed: Bool, unroll: Int, heads: Int = 1](q: In, kv: BF, y: Out, offset: Int32, length: Int32, parts: Int32):
    var lane = global_idx.x & 31
    var r = ((lane >> 2) & 4) + ((lane >> 1) & 3)
    var c = ((lane >> 1) & 4) + ((lane & 1) << 1)
    var h = ((global_idx.x >> 5) & (4//heads-1)) * heads + global_idx.y * 4
    var tile = global_idx.x // (128//heads)*8
    var part = global_idx.z
    var row = min(tile+r,Int(length)-1)
    var start = row*4096+h*256+c
    var blocks = Int(offset) >> 5
    var lo = part*blocks // Int(parts)
    var end = (part+1)*blocks // Int(parts)
    if part+1 == Int(parts):
        end = (Int(offset)+min(tile+8,Int(length))+31) >> 5
    var acc = SIMD[DType.float32,64*heads](0)
    var peak = SIMD[DType.float32,heads](-1e30)
    var den = SIMD[DType.float32,heads](0)
    for block in range(lo,end):
        var base = (block*4 + (h>>2))*16384
        var s = SIMD[DType.float32,8*heads](0)
        for group in range(0,32,unroll):
            comptime for u in range(unroll):
                var d = group+u
                var k = SIMD[DType.bfloat16,8](0)
                comptime if packed:
                    k = kv.unsafe_load[width=8, alignment=16](base+d*256+lane*8)
                else:
                    comptime for j in range(4):
                        var pair = kv.unsafe_load[width=2](base+(d*8+r)*32+8*j+c)
                        k[2*j], k[2*j+1] = pair[0],pair[1]
                comptime for t in range(heads):
                    var a = q.unsafe_load[width=2](start+t*256+8*d)
                    comptime for j in range(4):
                        comptime ix = t*8+2*j
                        var v = SIMD[DType.bfloat16,2](k[2*j],k[2*j+1])
                        var z = mixed[DType.float32](a,v,Pair(s[ix],s[ix+1]))
                        s[ix],s[ix+1] = z[0],z[1]
        var scale = SIMD[DType.float32,heads](0)
        comptime for t in range(heads):
            var scores = SIMD[DType.float32,8](0)
            comptime for j in range(8):
                scores[j] = s[t*8+j]*Float32(1.44269504089/16)
            if (block+1)*32 > Int(offset)+tile:
                comptime for j in range(8):
                    if block*32+8*(j//2)+c+j%2 > Int(offset)+row:
                        scores[j] = Float32(-1e30)
            var top = max(peak[t],scores.reduce_max())
            top = max(top,warp.shuffle_xor(top,UInt32(1)))
            top = max(top,warp.shuffle_xor(top,UInt32(8)))
            scale[t] = power(peak[t]-top)
            peak[t] = top
            comptime for j in range(8):
                scores[j] = power(scores[j]-peak[t])
                s[t*8+j] = scores[j]
            den[t] = den[t]*scale[t]+scores.reduce_add()
        comptime for d in range(32):
            comptime for t in range(heads):
                comptime a = t*64+2*d
                acc[a] *= scale[t]
                acc[a+1] *= scale[t]
            var values = SIMD[DType.bfloat16,8](0)
            comptime if packed:
                values = kv.unsafe_load[width=8, alignment=16](base+8192+d*256+lane*8)
            comptime for j in range(4):
                var v = SIMD[DType.bfloat16,2](values[2*j],values[2*j+1])
                comptime if not packed:
                    v = kv.unsafe_load[width=2](base+8192+(8*j+r)*256+8*d+c)
                comptime for t in range(heads):
                    comptime ix = t*8+2*j
                    comptime a = t*64+2*d
                    var o = mixed[DType.float32](Pair(s[ix],s[ix+1]),v,Pair(acc[a],acc[a+1]))
                    acc[a],acc[a+1] = o[0],o[1]
    # The four lanes share a maximum, so reduce the denominator only once.
    comptime for t in range(heads):
        var total = den[t]
        total += warp.shuffle_xor(total,UInt32(1))
        total += warp.shuffle_xor(total,UInt32(8))
        if tile+r < Int(length):
            var dst = (part*Int(length)*16 + row*16 + h+t)*260
            if c==0:
                y.unsafe_store(dst+256,Pair(peak[t],total))
            comptime for d in range(32):
                comptime a = t*64+2*d
                y.unsafe_store(dst+c+8*d,Pair(acc[a],acc[a+1]))


def twinStrip(q: In, kv: BF, y: Out, offset: Int32, length: Int32, parts: Int32):
    stream[False,2,2](q,kv,y,offset,length,parts)


def vecTwin(q: In, kv: BF, y: Out, offset: Int32, length: Int32, parts: Int32):
    stream[True,2,2](q,kv,y,offset,length,parts)


def loopStrip(q: In, kv: BF, y: Out, offset: Int32, length: Int32, parts: Int32):
    stream[False,4](q,kv,y,offset,length,parts)


def vecStrip(q: In, kv: BF, y: Out, offset: Int32, length: Int32, parts: Int32):
    stream[True,1](q,kv,y,offset,length,parts)


def vecQuad(q: In, kv: BF, y: Out, offset: Int32, length: Int32, parts: Int32):
    stream[True,4](q,kv,y,offset,length,parts)


def main() raises:
    var ctx = DeviceContext()
    _ = ctx.compile_function[twinStrip]()
    _ = ctx.compile_function[vecTwin]()
    _ = ctx.compile_function[packCache]()
    _ = ctx.compile_function[unpackCache]()
    _ = ctx.compile_function[loopStrip]()
    _ = ctx.compile_function[vecStrip]()
    _ = ctx.compile_function[vecQuad]()
