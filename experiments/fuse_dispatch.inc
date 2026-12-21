// The choice is per synchronized context in the search, constant on a server.

static int fuse_try(ggml_metal_op_t ctx, int idx) {
    auto *op=ctx->node(idx);
    bool norm=op->op==GGML_OP_RMS_NORM;
    if (norm) {
        if (op->ne[0]!=128 || fuse_norm_slot()<0) return 0;
    } else {
        if (op->ne[1]!=1) return 0;
        if (op->ne[0]==8192 && step_op(op)==3) return int(step_project(ctx,idx,3));
        if (op->ne[0]!=2560 && op->ne[0]!=9216) return 0;
    }
    if (!ctx->use_fusion()) return 0;
    int n=1;
    auto *f=ctx->can_fuse(idx,GGML_METAL_FUSION_FULL,&n);
    if (!f) return 0;
    auto id=ggml_metal_fusion_get_id(f);
    if (id==GGML_METAL_FUSION_STEP_ADD) {
        if (!step_project(ctx,idx,2)) return 0;
    } else if (id==GGML_METAL_FUSION_STEP_PAIR || id==GGML_METAL_FUSION_GATED_RMS) {
        auto *y=ctx->node(idx+n-1);
        int slot=norm ? fuse_norm_slot() : fuse_ffn_slot();
        auto *a=norm ? op->src[0] : y->src[0]->src[0];
        auto *b=norm ? ctx->node(idx+1)->src[1] : y->src[1]->src[0];
        auto *c=norm ? ctx->node(idx+2)->src[0] : op->src[1];
        ggml_metal_buffer_id buf[]={ggml_metal_get_buffer_id(a),ggml_metal_get_buffer_id(b),
            ggml_metal_get_buffer_id(c),ggml_metal_get_buffer_id(y)};
        if (!lab_step_bind(ctx->enc,buf,4,1,slot))return 0;
        if (norm) ggml_metal_encoder_set_bytes(ctx->enc,op->op_params,sizeof(float),4);
        int threads=norm ? (slot==0 ? 32 : 128) : 64;
        // 8/16 lanes per branch for tandem, two rows per group for shared.
        int total=norm ? 32*32 : 9216*(slot==2 ? 16 : slot==3 ? 32 : slot==8 ? 8 : 16);
        ggml_metal_encoder_dispatch_threadgroups(ctx->enc,total/threads,1,1,threads,1,1);
        step_hit(slot);
    } else return 0;
    ctx->count_fusions(f);
    return n;
}
