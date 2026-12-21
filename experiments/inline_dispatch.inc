extern "C" bool lab_bind_verify(ggml_metal_encoder_t enc, const ggml_metal_buffer_id *buffers);

static bool lab_dispatch_verify(ggml_metal_op_t ctx, int idx) {
    auto *y = ctx->node(idx+2);
    auto *gate = y->src[0]->src[0], *up = y->src[1]->src[0], *x = y->src[0]->src[1];
    ggml_metal_buffer_id buffers[] = {ggml_metal_get_buffer_id(gate), ggml_metal_get_buffer_id(up),
                                     ggml_metal_get_buffer_id(x), ggml_metal_get_buffer_id(y)};
    for (const auto &buf : buffers) if (!buf.metal || buf.offs % 16) return false;
    if (!lab_bind_verify(ctx->enc, buffers)) return false;
    // Four SIMD groups, two output rows per group. A pair shares weights.
    ggml_metal_encoder_dispatch_threadgroups(ctx->enc, 9216/8, 1, 1, 128, 1, 1);
    static const bool trace = getenv("LAB_AIR_TRACE") != nullptr;
    static thread_local unsigned count = 0;
    if (++count <= 33 || trace) fprintf(stderr, "LAB_AIR dispatch %s %s %s\n", gate->name, up->name, y->name);
    return true;
}
