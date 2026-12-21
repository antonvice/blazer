static bool step_tensor(const ggml_tensor *a, int w, int h, int n) {
    return a && a->type==GGML_TYPE_F32 && a->ne[0]==w && a->ne[1]==h && a->ne[2]==n &&
           a->ne[3]==1 && ggml_is_contiguous(a);
}

// The first solo step can replay inputs left by a partially accepted batch.
// Preserve the cache copy fusion and its exact state destination.
static bool step_delta(ggml_metal_encoder_t enc, ggml_tensor *y, ggml_metal_buffer_id state, bool fused) {
    int slot=step_choice(5);
    if (slot<0)return false;
    auto a=y->src;
    const int pending=a[6]?ggml_get_op_params_i32(y,1):0;
    if (y->type!=GGML_TYPE_F32 || !ggml_is_contiguous(y) || ggml_get_op_params_i32(y,0)!=1 ||
        !step_tensor(a[0],128,16,1) || !step_tensor(a[1],128,16,1) ||
        !step_tensor(a[3],1,32,1) || !step_tensor(a[4],1,32,1) || !step_tensor(a[5],128,128,32) ||
        a[2]->type!=GGML_TYPE_F32 || a[2]->ne[0]!=128 || a[2]->ne[1]!=32 || a[2]->ne[2]!=1 ||
        a[2]->ne[3]!=1 || a[2]->nb[0]!=4 || a[2]->nb[1]!=512) return false;
    if (a[6] && (pending<=0 || ggml_get_op_params_i32(y,2) || !step_tensor(a[6],128,16,pending) ||
        !step_tensor(a[7],128,32,pending) || !step_tensor(a[8],1,32,2*pending) ||
        !a[9] || a[9]->type!=GGML_TYPE_I32 || ggml_nelements(a[9])!=1)) return false;
    ggml_metal_buffer_id buf[12];
    for (int i=0;i<10;i++) buf[i]=ggml_metal_get_buffer_id(a[i]?a[i]:a[0]);
    buf[10]=ggml_metal_get_buffer_id(y);
    buf[11]=state;
    if(!fused)buf[11].offs+=4096*sizeof(float);
    if(!lab_step_bind(enc,buf,12,2,slot))return false;
    int32_t cap=pending;
    ggml_metal_encoder_set_bytes(enc,&cap,sizeof(cap),12);
    ggml_metal_encoder_dispatch_threadgroups(enc,4096/(4*(slot==10?1:4)),1,1,128,1,1);
    step_hit(slot);
    return true;
}
