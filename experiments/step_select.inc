// Only recognized, dense, one-position Qwen3.5-4B projections may enter this test.
// Read the choice at graph encoding time so the benchmark can rotate after sync.
#include <cstdlib>
#include <cstring>
static int step_choice(int op) {
    const char *s=getenv("LAB_SOLO");
    if (!s || strlen(s)!=7 || (op==6 && s[op]!='1')) return -1;
    return s[op]=='1' || s[op]=='2' ? 2*op+(s[op]-'1') : -1;
}

static int step_op(const ggml_tensor *mm) {
    const auto *w=mm->src[0], *x=mm->src[1];
    if (mm->ne[1]!=1 || !ggml_is_matrix(mm) || !ggml_is_matrix(w) || !ggml_is_matrix(x) ||
        mm->type!=GGML_TYPE_F32 || x->type!=GGML_TYPE_F32 ||
        !ggml_is_contiguous(w) || !ggml_is_contiguous(x) || !ggml_is_contiguous(mm) ||
        ggml_get_src_scale(mm,0) || ggml_get_src_scale(mm,1) ||
        ggml_prec_get_acc(mm)==GGML_PREC_F32_PEDANTIC || !strncmp(w->name,"blk.32.",7)) return -1;
    if (w->ne[0]==9216 && w->ne[1]==2560 && strstr(w->name,".ffn_down.weight"))
        return w->type==GGML_TYPE_Q4_K ? 0 : w->type==GGML_TYPE_Q6_K ? 1 : -1;
    if (w->ne[0]==4096 && w->ne[1]==2560 && w->type==GGML_TYPE_Q5_K && strstr(w->name,".ssm_out.weight")) return 2;
    if (w->ne[0]==2560 && w->ne[1]==8192 && w->type==GGML_TYPE_Q5_K && strstr(w->name,".attn_qkv.weight")) return 3;
    if (w->ne[0]==2560 && w->ne[1]==4096 && w->type==GGML_TYPE_Q4_K && strstr(w->name,".attn_gate.weight")) return 4;
    return -1;
}
