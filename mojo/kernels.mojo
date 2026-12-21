from std.math import fma, sqrt
from std.sys.intrinsics import llvm_intrinsic

comptime Bytes = Pointer[UInt8, ImmUntrackedOrigin]
comptime Input = Pointer[Float32, ImmUntrackedOrigin]
comptime Output = Pointer[Float32, MutUntrackedOrigin]
comptime F32x4 = SIMD[DType.float32, 4]
comptime I32x4 = SIMD[DType.int32, 4]
comptime I8x16 = SIMD[DType.int8, 16]


def dot(acc: I32x4, left: I8x16, right: I8x16) -> I32x4:
    return llvm_intrinsic[
        "llvm.aarch64.neon.sdot.v4i32.v16i8", I32x4, has_side_effect=False
    ](acc, left, right)


def scale(block: Bytes) -> Float32:
    return Float32(block.unsafe_bitcast[Float16]().unsafe_load())


def pairwise_sum(v: F32x4) -> Float32:
    # Match the adjacent-pair reduction in the ARM NEON and assembly versions.
    return (v[0] + v[1]) + (v[2] + v[3])


def accumulate(
    acc: F32x4, weight: Bytes, x_lo: I8x16, x_hi: I8x16, x_scale: Float32
) -> F32x4:
    var packed = weight.unsafe_load[width=16](2)
    var lo = (packed & 15).cast[DType.int8]() - 8
    var hi = (packed >> 4).cast[DType.int8]() - 8
    var total = dot(dot(I32x4(0), lo, x_lo), hi, x_hi)
    return fma(total.cast[DType.float32](), F32x4(scale(weight) * x_scale), acc)


@export("q4_dot2_mojo")
def q4_dot2_mojo(
    blocks: UInt, row0: Bytes, row1: Bytes, x: Bytes, result: Output
) abi("C"):
    var a = F32x4(0)
    var b = F32x4(0)
    for i in range(Int(blocks)):
        # ggml Q8_0 has a two-byte scale followed by 32 signed bytes.
        var xb = x.unsafe_offset(i * 34)
        var values = xb.unsafe_bitcast[Int8]()
        var lo = values.unsafe_load[width=16](2)
        var hi = values.unsafe_load[width=16](18)
        var dx = scale(xb)
        a = accumulate(a, row0.unsafe_offset(i * 18), lo, hi, dx)
        b = accumulate(b, row1.unsafe_offset(i * 18), lo, hi, dx)
    result.unsafe_store(0, pairwise_sum(a))
    result.unsafe_store(1, pairwise_sum(b))


@export("rms_mojo")
def rms_mojo(x: Input, y: Output, width: UInt, eps: Float32) abi("C"):
    rms_impl[False](x, y, width, eps)


@export("rms_mojo_neon")
def rms_mojo_neon(x: Input, y: Output, width: UInt, eps: Float32) abi("C"):
    rms_impl[True](x, y, width, eps)


def rms_impl[use_neon_reduction: Bool](x: Input, y: Output, width: UInt, eps: Float32):
    # Same contract as rms_asm: positive width divisible by 16.
    var a = F32x4(0)
    var b = F32x4(0)
    var c = F32x4(0)
    var d = F32x4(0)
    for block in range(Int(width // 16)):
        var i = block * 16
        var v0 = x.unsafe_load[width=4](i)
        var v1 = x.unsafe_load[width=4](i + 4)
        var v2 = x.unsafe_load[width=4](i + 8)
        var v3 = x.unsafe_load[width=4](i + 12)
        a = fma(v0, v0, a)
        b = fma(v1, v1, b)
        c = fma(v2, v2, c)
        d = fma(v3, v3, d)
    var sums = (a + b) + (c + d)
    var sum_squares: Float32
    comptime if use_neon_reduction:
        var pairs = llvm_intrinsic[
            "llvm.aarch64.neon.faddp.v4f32", F32x4, has_side_effect=False
        ](sums, sums)
        sum_squares = pairs[0] + pairs[1]
    else:
        sum_squares = pairwise_sum(sums)
    var factor = 1 / sqrt(sum_squares / Float32(width) + eps)
    for block in range(Int(width // 16)):
        var i = block * 16
        var v0 = x.unsafe_load[width=4](i)
        var v1 = x.unsafe_load[width=4](i + 4)
        var v2 = x.unsafe_load[width=4](i + 8)
        var v3 = x.unsafe_load[width=4](i + 12)
        y.unsafe_store(i, v0 * factor)
        y.unsafe_store(i + 4, v1 * factor)
        y.unsafe_store(i + 8, v2 * factor)
        y.unsafe_store(i + 12, v3 * factor)
