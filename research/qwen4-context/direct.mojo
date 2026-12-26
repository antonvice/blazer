"""Fuse gate, up and SiLU directly on the GGUF's 144-byte Q4_K blocks."""
from max.gpu import global_idx
from max.gpu.host import DeviceContext
from max.gpu.primitives import warp
from std.sys import argv
from std.time import perf_counter_ns
from ffn_lane import Bytes, Floats, V, Pair, swiglu, weights
from ffn_gpu import fused


@always_inline
def project(w: Bytes, i: Int, offset: Int, lo: V, hi: V, sums: Pair) -> Float32:
    var d = w.unsafe_bitcast[Float16]().unsafe_load[width=2]().cast[DType.float32]()
    var s = w.unsafe_load[width=2](4 + (i & 2))
    var m = w.unsafe_load[width=2](8 + (i & 2))
    if i >= 4:
        var upper = w.unsafe_load[width=2](12 + (i & 2))
        s = (upper & 15) | ((s >> 6) << 4)
        m = (upper >> 4) | ((m >> 6) << 4)
    var q = w.unsafe_load[width=8](16 + i * 16 + offset)
    var scale = (s & 63).cast[DType.float32]()
    var bias = (m & 63).cast[DType.float32]()
    var a = (lo * (q & 15).cast[DType.float32]()).reduce_add()
    var b = (hi * (q >> 4).cast[DType.float32]()).reduce_add()
    return d[0] * (a * scale[0] + b * scale[1]) - d[1] * (sums * bias).reduce_add()


def direct(gate: Bytes, up: Bytes, x: Floats, y: Pointer[Float32, MutUntrackedOrigin]):
    var lane = global_idx.x & 31
    var row = global_idx.x >> 5
    var offset = 8 * (lane & 3)
    var acc = Pair(0)
    for j in range(lane >> 2, 32, 8):
        var lo = x.unsafe_load[width=8](j * 64 + offset)
        var hi = x.unsafe_load[width=8](j * 64 + offset + 32)
        var sums = Pair(lo.reduce_add(), hi.reduce_add())
        var pos = (row * 8 + (j >> 2)) * 144
        var k = 2 * (j & 3)
        acc[0] += project(gate.unsafe_offset(pos), k, offset, lo, hi, sums)
        acc[1] += project(up.unsafe_offset(pos), k, offset, lo, hi, sums)
    var g = warp.sum(acc[0])
    var u = warp.sum(acc[1])
    if lane == 0:
        y.unsafe_store(row, swiglu(g, u))


def main() raises:
    if len(argv()) != 2:
        raise Error("Expected a Qwen4 capture")
    var path = argv()[1] + "/"
    var gate = open(path+"gate.q4k","r").read_bytes()
    var up = open(path+"up.q4k","r").read_bytes()
    var x = open(path+"input.f32","r").read_bytes()
    var reference = open(path+"swiglu.f32","r").read_bytes()
    comptime rows = 4096
    if len(gate)!=rows*8*144 or len(up)!=len(gate) or len(x)!=8192 or len(reference)!=rows*4:
        raise Error("Expected eight 512x2048 expert pairs")
    var ctx = DeviceContext()
    var a = ctx.enqueue_create_buffer[DType.uint8](len(gate))
    var b = ctx.enqueue_create_buffer[DType.uint8](len(up))
    var input = ctx.enqueue_create_buffer[DType.float32](2048)
    var outbuf = ctx.enqueue_create_buffer[DType.float32](rows)
    ctx.enqueue_copy(a,gate.unsafe_ptr())
    ctx.enqueue_copy(b,up.unsafe_ptr())
    ctx.enqueue_copy(input,x.unsafe_ptr().unsafe_bitcast[Float32]())
    var ga = weights(path+"gate.q4k", rows*8)
    var gb = weights(path+"up.q4k", rows*8)
    var pa = ctx.enqueue_create_buffer[DType.uint8](len(ga))
    var pb = ctx.enqueue_create_buffer[DType.uint8](len(gb))
    ctx.enqueue_copy(pa,ga.unsafe_ptr())
    ctx.enqueue_copy(pb,gb.unsafe_ptr())
    var result = List[Float32](length=rows,fill=0)
    var kernel = ctx.compile_function[direct]()
    var packed = ctx.compile_function[fused]()
    ctx.synchronize()
    for r in range(-32, 96):
        var samples = List[Int](length=8,fill=0)
        for j in range(4):
            var i = (r + 32 + j) % 4
            var threads = 32 << i
            for k in range(2):
                var layout = (r + 32 + k) % 2
                var t = perf_counter_ns()
                if layout:
                    ctx.enqueue_function(packed,pa,pb,input,outbuf,Int32(32),grid_dim=rows*32//threads,block_dim=threads)
                else:
                    ctx.enqueue_function(kernel,a,b,input,outbuf,grid_dim=rows*32//threads,block_dim=threads)
                ctx.synchronize()
                samples[4*layout+i] = Int(perf_counter_ns()-t)
                if r == -1:
                    ctx.enqueue_copy(result.unsafe_ptr(),outbuf)
                    ctx.synchronize()
                    var err = Float64(0)
                    var norm = Float64(0)
                    for row in range(rows):
                        var v = Float64(reference.unsafe_ptr().unsafe_bitcast[Float32]().unsafe_load(row))
                        var delta = Float64(result[row])-v
                        err += delta*delta
                        norm += v*v
                    if not (norm>0 and err <= norm*1e-8):
                        raise Error("Block parity failure")
                    print("relative L2", (err/norm)**0.5)
        if r >= 0:
            print(samples)
    _ = gate^
    _ = up^
    _ = x^
    _ = ga^
    _ = gb^
