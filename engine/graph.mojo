"""Qwen hybrid decoder block. The backend supplies graph nodes and tensor storage."""
from std.ffi import external_call

# These handles are opaque tensor pointers. The temporary builder lives only
# during graph construction; neither tensor storage nor device memory crosses it.
def node[op: Int32](builder: UInt, x: UInt, y: UInt = 0) -> UInt:
    return external_call["lab_build_node", UInt](builder, op, x, y)


@export("lab_qwen_block")
def qwen_block(builder: UInt, x: UInt, recurrent: Int32, crop: Int32) abi("C") -> UInt:
    var norm = node[0](builder, x)  # attention RMSNorm
    var attn: UInt
    if recurrent:
        attn = node[1](builder, norm)  # Gated DeltaNet
    else:
        attn = node[2](builder, norm)  # gated grouped-query attention
    var skip = x
    if crop:
        attn = node[3](builder, attn)
        skip = node[3](builder, skip)
    var residual = node[4](builder, attn, skip)
    var post_norm = node[5](builder, residual)
    var mlp = node[6](builder, post_norm)  # dense or routed and shared experts
    return node[7](builder, mlp, residual)


@export("lab_mtp_projection")
def mtp_projection(builder: UInt, ctx: UInt, token_embedding: UInt, hidden: UInt) abi("C") -> UInt:
    """Build the NextN input from the verified hidden state and next-token embedding."""
    var h_norm = node[0](builder, hidden)
    var e_norm = node[1](builder, token_embedding)
    var joined = external_call["ggml_concat", UInt](ctx, e_norm, h_norm, Int32(0))
    return node[2](builder, joined)


@export("lab_silu_gate")
def silu_gate(ctx: UInt, normalized: UInt, gate: UInt) abi("C") -> UInt:
    """A shared graph expression; the selected backend can fuse the two operations."""
    var activated = external_call["ggml_silu", UInt](ctx, gate)
    return external_call["ggml_mul", UInt](ctx, normalized, activated)


@export("lab_dense_swiglu")
def dense_swiglu(builder: UInt, ctx: UInt, x: UInt) abi("C") -> UInt:
    """Bias-free dense feed-forward block shared by Qwen, its MTP head and Llama."""
    var up = node[0](builder, x)
    var gate = node[1](builder, x)
    var activated = external_call["ggml_swiglu_split", UInt](ctx, gate, up)
    return node[2](builder, activated)
