static bool fuse_norm(const ggml_metal_fusion *f,const ggml_tensor *const *t,
        const ggml_cgraph *gf,const int *ids,int idx,ggml_metal_fusion_mode mode) {
    auto *r=t[0], *m=t[1], *g=t[2], *y=t[3];
    auto *w=m->src[1];
    if (fuse_norm_slot()<0 || m->src[0]!=r || ggml_get_unary_op(g)!=GGML_UNARY_OP_SILU ||
        y->src[0]!=m || y->src[1]!=g || !strstr(w->name,".ssm_norm.weight") ||
        w->type!=GGML_TYPE_F32 || w->ne[0]!=128 || ggml_nelements(w)!=128 || !ggml_is_contiguous(w))return false;
    for (auto *v : {r,m,g,y,(const ggml_tensor *)r->src[0],(const ggml_tensor *)g->src[0]})
        if (v->type!=GGML_TYPE_F32 || v->ne[0]!=128 || v->ne[1]!=32 ||
            ggml_nelements(v)!=4096 || !ggml_is_contiguous(v))return false;
    if (mode==GGML_METAL_FUSION_FULL) {
        if (ggml_metal_fusion_overlap(y,w)) return false;
        for(auto *v : {r->src[0],g->src[0]})
            if (ggml_metal_fusion_overlap(y,v) && y->data!=v->data)return false;
    }
    return ggml_can_fuse_subgraph_ext(gf,ids+idx,4,f->ops.data(),ids+idx+3,1);
}

static bool fuse_add(const ggml_metal_fusion *, const ggml_tensor *const *t,
        const ggml_cgraph *,const int *,int,ggml_metal_fusion_mode mode) {
    if (step_choice(2)<0 || step_op(t[0])!=2) return false;
    auto *res=ggml_metal_mul_mat_add_residual(t[0],t[1]);
    return res && (mode==GGML_METAL_FUSION_STRUCTURAL ||
        (!ggml_metal_fusion_overlap(t[1],t[0]->src[0]) && !ggml_metal_fusion_overlap(t[1],t[0]->src[1]) &&
         (t[1]->data==res->data || !ggml_metal_fusion_overlap(t[1],res))));
}
