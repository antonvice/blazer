"""Apple SIMD-group products with BF16 right operand and FP32 accumulation."""
from std.ffi import external_call
from verify4_mma import Fragment, Pair


@always_inline
def mixed[dt: DType](x: SIMD[dt, 2], w: SIMD[DType.bfloat16, 2], acc: Pair) -> Pair:
    # AIR carries an 8x8 tile as 64 elements. Two belong to this lane.
    var a = SIMD[dt, 64](0)
    var b = SIMD[DType.bfloat16, 64](0)
    var c = Fragment(0)
    a[0], a[1] = x[0], x[1]
    b[0], b[1] = w[0], w[1]
    c[0], c[1] = acc[0], acc[1]
    comptime name = "air.simdgroup_matrix_8x8_multiply_accumulate.v64f32."
    comptime kind = "v64bf16" if dt == DType.bfloat16 else "v64f32"
    var d = external_call[name + kind + ".v64bf16.v64f32", Fragment](a, b, c)
    return Pair(d[0], d[1])
