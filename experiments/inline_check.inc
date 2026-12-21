// These are two branches into a SwiGLU, not an elementwise chain.
// Keep ggml's use-count, output, view and allocation checks for the group.
static bool lab_verify_pair(const ggml_metal_fusion *f, const ggml_tensor *const *nodes,
        const ggml_cgraph *gf, const int *indices, int idx, ggml_metal_fusion_mode mode) {
    const auto *a = nodes[0], *b = nodes[1], *y = nodes[2];
    const auto *x = a->src[1];
    auto matrix = [](const ggml_tensor *t, ggml_type type, int width, int rows) {
        return t && t->type == type && t->ne[0] == width && t->ne[1] == rows &&
               t->ne[2] == 1 && t->ne[3] == 1 && ggml_is_contiguous(t);
    };
    if (!matrix(x, GGML_TYPE_F32, 2560, LAB_AIR_TOKENS) || b->src[1] != x ||
        !matrix(y, GGML_TYPE_F32, 9216, LAB_AIR_TOKENS) || ggml_get_glu_op(y) != GGML_GLU_OP_SWIGLU ||
        y->op_params[1] != 0 || !((y->src[0] == a && y->src[1] == b) ||
                                  (y->src[0] == b && y->src[1] == a))) return false;
    for (const auto *p : {a,b}) {
        if (!matrix(p->src[0], GGML_TYPE_Q4_K, 2560, 9216) || !matrix(p, GGML_TYPE_F32, 9216, LAB_AIR_TOKENS) ||
            ggml_get_src_scale(p, 0) || ggml_get_src_scale(p, 1) ||
            ggml_prec_get_acc(p) == GGML_PREC_F32_PEDANTIC) return false;
        if (mode == GGML_METAL_FUSION_FULL &&
            (y->data == p->src[0]->data || y->data == x->data)) return false;
    }
    return ggml_can_fuse_subgraph_ext(gf, indices+idx, 3, f->ops.data(), indices+idx+2, 1);
}
