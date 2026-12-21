extern "C" bool lab_prompt_bind(ggml_metal_encoder_t, const ggml_metal_buffer_id *, int, int, int);
extern "C" bool lab_prompt_expand(ggml_metal_encoder_t, ggml_metal_buffer_id *, size_t, const char *);

static bool lab_prompt_tensor(const ggml_tensor *a, int w, int h, int n) {
    return a && a->type==GGML_TYPE_F32 && a->ne[0]==w && a->ne[1]==h && a->ne[2]==n &&
           a->ne[3]==1 && ggml_is_contiguous(a);
}

static bool lab_prompt_activate(ggml_metal_encoder_t enc, ggml_tensor *y) {
    const char *mode=getenv("LAB_ACT");
    if (!mode || (strcmp(mode,"4") && strcmp(mode,"8"))) return false;
    int n=y->ne[1];
    if (n<32 || n>512 || ggml_get_glu_op(y)!=GGML_GLU_OP_SWIGLU || y->op_params[1]!=0 ||
        !lab_prompt_tensor(y,9216,n,1) || !lab_prompt_tensor(y->src[0],9216,n,1) ||
        !lab_prompt_tensor(y->src[1],9216,n,1)) return false;
    ggml_metal_buffer_id buf[]={ggml_metal_get_buffer_id(y->src[0]),ggml_metal_get_buffer_id(y->src[1]),
                                ggml_metal_get_buffer_id(y)};
    int width=mode[0]-'0';
    if (!lab_prompt_bind(enc,buf,3,1,width==4?3:4)) return false;
    ggml_metal_encoder_dispatch_threadgroups(enc,n*9216/(128*width),1,1,128,1,1);
    if (getenv("LAB_PREFILL_TRACE")) fprintf(stderr,"LAB_ACT %d %d %s\n",width,n,y->name);
    return true;
}

static bool lab_prompt_delta(ggml_metal_encoder_t enc, ggml_tensor *y,
                             ggml_metal_buffer_id state_out, bool fused) {
    const char *mode=getenv("LAB_DELTA");
    if (!mode || (strcmp(mode,"1") && strcmp(mode,"2") && strcmp(mode,"4"))) return false;
    auto a=y->src;
    const int n=a[2]->ne[2];
    const int pending=a[6]?ggml_get_op_params_i32(y,1):0;
    if (n<32 || n>512 || y->type!=GGML_TYPE_F32 || !ggml_is_contiguous(y) ||
        ggml_get_op_params_i32(y,0)!=1 || !lab_prompt_tensor(a[0],128,16,n) ||
        !lab_prompt_tensor(a[1],128,16,n) || !lab_prompt_tensor(a[3],1,32,n) ||
        !lab_prompt_tensor(a[4],1,32,n) || !lab_prompt_tensor(a[5],128,128,32) ||
        a[2]->type!=GGML_TYPE_F32 || a[2]->ne[0]!=128 || a[2]->ne[1]!=32 || a[2]->ne[3]!=1 ||
        a[2]->nb[0]!=4 || a[2]->nb[1]!=512 || (a[2]->nb[2]!=32768 && a[2]->nb[2]!=16384)) return false;
    if (a[6] && (pending<=0 || ggml_get_op_params_i32(y,2) || !lab_prompt_tensor(a[6],128,16,pending) ||
        !lab_prompt_tensor(a[7],128,32,pending) || !lab_prompt_tensor(a[8],1,32,2*pending) ||
        !a[9] || a[9]->type!=GGML_TYPE_I32 || ggml_nelements(a[9])!=1)) return false;
    ggml_metal_buffer_id buf[12];
    for (int i=0;i<10;++i) buf[i]=ggml_metal_get_buffer_id(a[i]?a[i]:a[0]);
    buf[10]=ggml_metal_get_buffer_id(y);
    buf[11]=state_out;
    if (!fused) buf[11].offs+=size_t(n)*4096*sizeof(float);
    int tile=mode[0]-'0';
    if (!lab_prompt_bind(enc,buf,12,2,tile==1?0:tile==2?1:2)) return false;
    int32_t scalars[]={n,int32_t(a[2]->nb[2]/4),pending};
    for (int i=0;i<3;i++) ggml_metal_encoder_set_bytes(enc,&scalars[i],sizeof(int32_t),12+i);
    ggml_metal_encoder_dispatch_threadgroups(enc,4096/(4*tile),1,1,128,1,1);
    if (getenv("LAB_PREFILL_TRACE")) fprintf(stderr,"LAB_DELTA %d %d %d %d\n",tile,n,pending,int(fused));
    return true;
}

// Only immutable gate/up weights in this single-model experiment.
static bool lab_prompt_gate(const ggml_tensor *y) {
    const auto *w=y->src[0];
    const int n=y->ne[1];
    if (n<32 || n>512 || w->type!=GGML_TYPE_Q4_K ||
        w->ne[0]!=2560 || w->ne[1]!=9216 || !ggml_is_matrix(w) || !ggml_is_contiguous(w) ||
        !lab_prompt_tensor(y->src[1],2560,n,1) || !lab_prompt_tensor(y,9216,n,1) ||
        !w->buffer || ggml_backend_buffer_get_usage(w->buffer)!=GGML_BACKEND_BUFFER_USAGE_WEIGHTS ||
        !(strstr(w->name,".ffn_gate.weight") || strstr(w->name,".ffn_up.weight")) ||
        ggml_get_src_scale(y,0) || ggml_get_src_scale(y,1) ||
        (ggml_prec_get_src(y,1)!=GGML_PREC_UNDEFINED && ggml_prec_get_src(y,1)!=GGML_PREC_F16) || ggml_prec_get_acc(y)==GGML_PREC_F32_PEDANTIC) return false;
    return true;
}

static bool lab_prompt_fused(ggml_metal_encoder_t enc, ggml_tensor *y) {
    const char *mode=getenv("LAB_FUSED");
    if (!mode || !lab_prompt_gate(y)) return false;
    const int slot=!strcmp(mode,"16")?6:!strcmp(mode,"32")?7:
                   !strcmp(mode,"wide16")?8:!strcmp(mode,"wide32")?9:
                   !strcmp(mode,"shared")?10:!strcmp(mode,"padded")?11:!strcmp(mode,"ping")?12:
                   !strcmp(mode,"block8")?13:!strcmp(mode,"block8x2")?14:-1;
    if (slot<0) return false;
    int32_t n=y->ne[1];
    const int tile=slot==6?16:32, rows=slot==9?32:slot>=8?16:8;
    ggml_metal_buffer_id buf[]={ggml_metal_get_buffer_id(y->src[0]),ggml_metal_get_buffer_id(y->src[1]),
                                ggml_metal_get_buffer_id(y)};
    if (!lab_prompt_bind(enc,buf,3,1,slot)) return false;
    ggml_metal_encoder_set_bytes(enc,&n,sizeof(n),3);
    ggml_metal_encoder_dispatch_threadgroups(enc,(9216/(4*rows))*((n+tile-1)/tile),1,1,128,1,1);
    if (getenv("LAB_PREFILL_TRACE")) fprintf(stderr,"LAB_FUSED %s %d %s\n",mode,n,y->src[0]->name);
    return true;
}

static bool lab_prompt_half(ggml_metal_encoder_t enc, ggml_tensor *y, ggml_metal_buffer_id *weight) {
    if (!getenv("LAB_EXPAND") || !lab_prompt_gate(y)) return false;
    const auto *w=y->src[0];
    const int n=y->ne[1];
    if (!lab_prompt_expand(enc,weight,ggml_nelements(w),w->name)) return false;
    if (getenv("LAB_PREFILL_TRACE")) fprintf(stderr,"LAB_EXPAND %d %s\n",n,w->name);
    return true;
}
