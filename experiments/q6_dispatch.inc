extern "C" bool lab_bind_q6(ggml_metal_encoder_t, const ggml_metal_buffer_id *, int);

static bool lab_q6(ggml_metal_op_t ctx, ggml_tensor *y) {
    auto *w = y->src[0], *x = y->src[1];
    if (w->type != GGML_TYPE_Q6_K || w->ne[0] != 2560 || w->ne[1] != 248320) return false;
    auto matrix = [](const ggml_tensor *t, int cols, int rows) {
        return t->ne[0] == cols && t->ne[1] == rows && t->ne[2] == 1 && t->ne[3] == 1 && ggml_is_contiguous(t);
    };
    int n = y->ne[1];
    if ((n != 1 && n != 2) || x->type != GGML_TYPE_F32 || y->type != GGML_TYPE_F32 ||
        !matrix(x,2560,n) || !matrix(y,248320,n) || !matrix(w,2560,248320) ||
        ggml_get_src_scale(y,0) || ggml_get_src_scale(y,1) ||
        ggml_prec_get_acc(y) == GGML_PREC_F32_PEDANTIC) return false;

    const char *mode = getenv(n == 1 ? "LAB_Q6_FIRST" : "LAB_Q6");
    if (!mode || !*mode) return false;
    int slot = -1;
    if (n == 1 && !strcmp(mode, "single")) slot = 3;
    if (n == 2 && !strcmp(mode, "pair4")) slot = 0;
    if (n == 2 && !strcmp(mode, "pair2")) slot = 1;
    if (n == 2 && !strcmp(mode, "tiled")) slot = 2;
    if (n == 2 && !strcmp(mode, "four")) slot = 4;
    if (n == 2 && !strcmp(mode, "narrow")) slot = 5;
    if (n == 2 && !strcmp(mode, "compact")) slot = 6;
    if (n == 1 && !strcmp(mode, "first")) slot = 7;
    if (slot < 0) return false;
    ggml_metal_buffer_id args[] = {ggml_metal_get_buffer_id(w), ggml_metal_get_buffer_id(x), ggml_metal_get_buffer_id(y)};
    for (auto &buf : args) if (!buf.metal || buf.offs % 16) return false;
    if (!lab_bind_q6(ctx->enc, args, slot)) return false;
    constexpr int tile[] = {1,1,2,2,4,2,4,4};
    ggml_metal_encoder_dispatch_threadgroups(ctx->enc, 248320/(4*tile[slot]), 1, 1, 128, 1, 1);
    if (getenv("LAB_Q6_TRACE")) fprintf(stderr, "LAB_Q6 %s %s %s\n", mode, w->name, y->name);
    return true;
}
