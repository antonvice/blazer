// The FFN eligibility checks are shared with the one- and two-position tests.
extern "C" bool lab_bind_four(ggml_metal_encoder_t, const ggml_metal_buffer_id *, int, int);

static bool lab_four(ggml_metal_op_t ctx, int idx, int &nodes) {
    auto *op = ctx->node(idx);
    auto *w = op->src[0], *x = op->src[1];
    if (op->ne[1] != 4) return false;
    const char *trace = getenv("LAB_V4_TRACE");
    if (w->type == GGML_TYPE_Q6_K && w->ne[0] == 2560 && w->ne[1] == 248320) {
        const char *mode = getenv("LAB_V4_HEAD");
        if (!mode || x->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32 ||
            !ggml_is_matrix(w) || !ggml_is_matrix(x) || !ggml_is_matrix(op) ||
            x->ne[0]!=2560 || x->ne[1]!=4 || op->ne[0]!=248320 ||
            !ggml_is_contiguous(w) || !ggml_is_contiguous(x) || !ggml_is_contiguous(op) ||
            ggml_get_src_scale(op,0) || ggml_get_src_scale(op,1) ||
            ggml_prec_get_acc(op)==GGML_PREC_F32_PEDANTIC) return false;
        const int slot = !strcmp(mode,"head1") ? 2 : !strcmp(mode,"head2") ? 3 :
                         !strcmp(mode,"head4") ? 4 : !strcmp(mode,"narrow2") ? 5 :
                         !strcmp(mode,"scale2") ? 6 : !strcmp(mode,"scale4") ? 7 :
                         !strcmp(mode,"mma1") ? 8 : !strcmp(mode,"mma2") ? 9 :
                         !strcmp(mode,"mma4") ? 10 : -1;
        if (slot<0) return false;
        // Rows per 128-thread group. Matrix variants split K across four warps.
        constexpr int rows[] = {0,0,4,8,16,8,8,16,8,16,32};
        ggml_metal_buffer_id buf[]={ggml_metal_get_buffer_id(w),ggml_metal_get_buffer_id(x),ggml_metal_get_buffer_id(op)};
        if (!lab_bind_four(ctx->enc,buf,3,slot)) return false;
        ggml_metal_encoder_dispatch_threadgroups(ctx->enc,248320/rows[slot],1,1,128,1,1);
        if (trace) fprintf(stderr,"LAB_V4 %s %s\n",mode,op->name);
        nodes=1;
        return true;
    }
    if (w->type!=GGML_TYPE_Q4_K || !ctx->use_fusion()) return false;
    const char *mode=getenv("LAB_V4_FFN");
    if (!mode) return false;
    const int slot=!strcmp(mode,"ffn1") ? 0 : !strcmp(mode,"ffn2") ? 1 : -1;
    if (slot<0) return false;
    auto *f=ctx->can_fuse(idx,GGML_METAL_FUSION_FULL,&nodes);
    if (!f || ggml_metal_fusion_get_id(f)!=GGML_METAL_FUSION_MOJO) return false;
    auto *y=ctx->node(idx+2);
    auto *gate=y->src[0]->src[0], *up=y->src[1]->src[0];
    ggml_metal_buffer_id buf[]={ggml_metal_get_buffer_id(gate),ggml_metal_get_buffer_id(up),
                               ggml_metal_get_buffer_id(x),ggml_metal_get_buffer_id(y)};
    if (!lab_bind_four(ctx->enc,buf,4,slot)) return false;
    ggml_metal_encoder_dispatch_threadgroups(ctx->enc,9216/(4*(slot+1)),1,1,128,1,1);
    if (trace && (trace[0]=='2' || !strcmp(y->name,"ffn_swiglu-0")))
        fprintf(stderr,"LAB_V4 %s %s\n",mode,y->name);
    ctx->count_fusions(f);
    return true;
}
