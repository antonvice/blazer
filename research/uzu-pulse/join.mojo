"""Merge residual add and the following 2560-wide RMSNorm in one M4 dispatch."""
from max.gpu import global_idx
from max.gpu.host import DeviceContext
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier
from std.ffi import external_call
from std.memory import stack_allocation
from qtip import F, Out, Codes, Input, stream


def join(x: Out, proj: F, weights: F, dst: Out):
    var i = global_idx.x
    var lane = i & 31
    var partial = stack_allocation[32, Float32, address_space=AddressSpace.SHARED]()
    var val = SIMD[DType.float32,4](0)
    var total = Float32(0)
    if i < 640:
        var p = proj.unsafe_load[width=4, alignment=4](4*i)
        val = x.unsafe_load[width=4, alignment=4](4*i)
        comptime for j in range(4):
            val[j] = Float32(BFloat16(val[j] + Float32(BFloat16(p[j]))))
            total = external_call["air.fma.f32",Float32](val[j],val[j],total)
        x.unsafe_store[alignment=4](4*i,val)
    total = external_call["air.simd_sum.f32",Float32](total)
    if lane == 0:
        partial.unsafe_store(i >> 5,total)
    barrier()
    var ss = external_call["air.simd_sum.f32",Float32](partial.unsafe_load(lane))
    var inv = external_call["air.fast_rsqrt.f32",Float32](ss / 2560 + 1e-6)
    if i < 640:
        var w = weights.unsafe_load[width=4,alignment=4](4*i)
        comptime for j in range(4):
            val[j] = Float32(BFloat16(val[j]*inv) * BFloat16(1 + w[j]))
        dst.unsafe_store[alignment=4](4*i,val)


def add26(w: Codes, x: Input, s: F, m: F, y: Out, k: Int32, level: Float32, stride: Int32, lut: Input):
    stream[2, 6, 8, True, False, False, True](w, x, s, m, y, k, level, stride, lut)


def add46(w: Codes, x: Input, s: F, m: F, y: Out, k: Int32, level: Float32, stride: Int32, lut: Input):
    stream[4, 6, 8, True, False, False, True](w, x, s, m, y, k, level, stride, lut)


def add47(w: Codes, x: Input, s: F, m: F, y: Out, k: Int32, level: Float32, stride: Int32, lut: Input):
    stream[4, 7, 8, True, False, False, True](w, x, s, m, y, k, level, stride, lut)


def add48(w: Codes, x: Input, s: F, m: F, y: Out, k: Int32, level: Float32, stride: Int32, lut: Input):
    stream[4, 8, 8, True, False, False, True](w, x, s, m, y, k, level, stride, lut)


def main() raises:
    var ctx = DeviceContext()
    _ = ctx.compile_function[join]()
    _ = ctx.compile_function[add26]()
    _ = ctx.compile_function[add46]()
    _ = ctx.compile_function[add47]()
    _ = ctx.compile_function[add48]()
