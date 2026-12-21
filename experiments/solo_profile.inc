// Instrument one server slot. The callback is optional because every positive
// reply to ggml's ask synchronizes the scheduler at that boundary.
struct lab_solo_profile {
    bool active=false, recurrent=false;
    bool replay=false;
    int layers=0, pending=-1, keep=-1;
    int pos=0;
    int64_t start=0, bytes=0, q4=0;
    int64_t us[5]={}, weights[5]={}, blocks[5]={};
    int count[5]={};

    static bool visit(ggml_tensor *op,bool ask,void *opaque) {
        auto &s=*static_cast<lab_solo_profile *>(opaque);
        if (s.replay && ask && op->op==GGML_OP_GATED_DELTA_NET) {
            // ggml_gated_delta_net_ext takes one int32 replay count per
            // sequence. The single-slot server has only one sequence.
            auto *n=op->src[9];
            int32_t value=-1;
            if (n) {
                GGML_ASSERT(ggml_nbytes(n)==sizeof(value) && n->type==GGML_TYPE_I32);
                ggml_backend_tensor_get(n,&value,0,sizeof(value));
            }
            int keep=n ? op->op_params[2] : -1;
            GGML_ASSERT(!s.layers || (s.pending==value && s.keep==keep));
            ++s.layers;
            s.pending=value;
            s.keep=keep;
        }
        if (!s.active) return false;
        if (ask) {
            if (op->op==GGML_OP_GATED_DELTA_NET) s.recurrent=true;
            if (op->op==GGML_OP_MUL_MAT && ggml_is_quantized(op->src[0]->type)) {
                auto *w=op->src[0];
                s.bytes+=ggml_nbytes(w);
                if (w->type==GGML_TYPE_Q4_K) s.q4+=ggml_nbytes(w);
            }
        }
        const std::string_view name=ggml_get_name(op);
        const int k=name.find("attn_residual-")==0 ? (s.recurrent ? 0 : 1) :
            name.find("ffn_swiglu-")==0 ? 2 : name.find("l_out-")==0 ? 3 :
            name=="result_output" ? 4 : -1;
        if (ask || k<0) return k>=0;
        const auto now=ggml_time_us();
        s.us[k]+=now-s.start;
        s.start=now;
        s.weights[k]+=s.bytes;
        s.blocks[k]+=s.q4;
        ++s.count[k];
        s.recurrent=false;
        s.bytes=s.q4=0;
        return true;
    }

    void finish() {
        if (replay) {
            fprintf(stderr,"SOLO_REPLAY [%d,%d,%d,%d]\n",pos,layers,pending,keep);
            replay=false;
        }
        if (!active) return;
        active=false;
        for(int k=0;k<5;k++)
            fprintf(stderr,"SOLO_GROUP [%d,%d,%d,%lld,%lld,%lld]\n",pos,k,count[k],
                    (long long)us[k],(long long)weights[k],(long long)blocks[k]);
    }
};
