"""Update a single-block drafter from verified target states, without scoring."""
from std.ffi import external_call


@export("lab_mtp_catchup")
def catchup(builder: UInt, graph: UInt, ctx: UInt, k: UInt, v: UInt,
            width: Int64, heads: Int64, rows: Int64) abi("C"):
    # Only the two cache writes are roots. ggml walks their dependencies,
    # leaving queries, attention, FFN and the LM head out of this graph.
    var keys = external_call["ggml_reshape_3d", UInt](ctx, k, width, heads, rows)
    var values = external_call["ggml_reshape_3d", UInt](ctx, v, width, heads, rows)
    var normalized = external_call["lab_build_node", UInt](builder, Int32(0), keys, UInt(0))
    var rotated = external_call["lab_build_node", UInt](builder, Int32(1), normalized, UInt(0))
    var write_k = external_call["lab_build_node", UInt](builder, Int32(2), rotated, UInt(0))
    var write_v = external_call["lab_build_node", UInt](builder, Int32(3), values, UInt(0))
    external_call["ggml_build_forward_expand", NoneType](graph, write_k)
    external_call["ggml_build_forward_expand", NoneType](graph, write_v)
