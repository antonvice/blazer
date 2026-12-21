"""A single projection with gate rows followed by up rows, then SwiGLU."""
from std.ffi import external_call


@export("lab_joined_ffn")
def joined_ffn(builder: UInt, ctx: UInt, x: UInt) abi("C") -> UInt:
    var joined = external_call["lab_build_node", UInt](builder, Int32(0), x, UInt(0))
    var activation = external_call["ggml_swiglu", UInt](ctx, joined)
    return external_call["lab_build_node", UInt](builder, Int32(1), activation, UInt(0))
