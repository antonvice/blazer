extern "C" bool lab_step_bind(ggml_metal_encoder_t, const ggml_metal_buffer_id *, int, int, int);

static void step_hit(int slot) {
    if (getenv("LAB_STEP_TRACE"))fprintf(stderr,"STEP_HIT %d\n",slot);
}

static bool step_project(ggml_metal_op_t ctx, int idx, int kind) {
    auto *mm=ctx->node(idx);
    const int slot=step_choice(kind);
    if (slot<0) return false;
    auto *dst=mm;
    auto *x=mm->src[1], *res=x;
    if (kind<=2) {
        dst=ctx->node(idx+1);
        res=dst->src[0]==mm ? dst->src[1] : dst->src[0];
    }
    ggml_metal_buffer_id buf[]={ggml_metal_get_buffer_id(mm->src[0]),ggml_metal_get_buffer_id(x),
        ggml_metal_get_buffer_id(res),ggml_metal_get_buffer_id(dst)};
    if (!lab_step_bind(ctx->enc,buf,4,1,slot))return false;
    const int lanes=kind<3 ? 32 : 16, rows=1+(slot&1);
    ggml_metal_encoder_dispatch_threadgroups(ctx->enc,mm->ne[0]*lanes/(64*rows),1,1,64,1,1);
    step_hit(slot);
    return true;
}

static bool step_pair(ggml_metal_op_t ctx, int idx) {
    auto *y=ctx->node(idx+2);
    auto *g=y->src[0], *u=y->src[1];
    ggml_metal_buffer_id buf[]={ggml_metal_get_buffer_id(g->src[0]),ggml_metal_get_buffer_id(u->src[0]),
        ggml_metal_get_buffer_id(g->src[1]),ggml_metal_get_buffer_id(y)};
    if (!lab_step_bind(ctx->enc,buf,4,1,12))return false;
    ggml_metal_encoder_dispatch_threadgroups(ctx->enc,9216/4,1,1,64,1,1);
    step_hit(12);
    return true;
}

static int step_try(ggml_metal_op_t ctx, int idx){
    auto *mm=ctx->node(idx);
    if (mm->ne[1]!=1) return 0;
    int kind=step_op(mm);
    if (kind>=3)return int(step_project(ctx,idx,kind));
    if (!ctx->use_fusion() || (kind<0 && (mm->ne[0]!=9216 || step_choice(6)<0)))return 0;
    int n=1;
    auto *f=ctx->can_fuse(idx,GGML_METAL_FUSION_FULL,&n);
    if (!f)return 0;
    auto id=ggml_metal_fusion_get_id(f);
    if ((id==GGML_METAL_FUSION_STEP_ADD && kind>=0 && step_project(ctx,idx,kind)) ||
        (id==GGML_METAL_FUSION_STEP_PAIR && step_pair(ctx,idx))) {
        ctx->count_fusions(f);
        return n;
    }
    return 0;
}
