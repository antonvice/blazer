// Load only the trained Qwen3.5-4B next-token block. The target owns both
// embedding lookups and the vocabulary projection.
#include "ggml.h"
#include "gguf.h"

struct Draft {
    Layer block{};
    Matrix eh{};
    Buffer enorm,hnorm,outnorm,embedding=alloc(B*K*4);
    Buffer alternateH[32],alternateS[32];

    explicit Draft(const char *path){
        ggml_context *ctx=nullptr;
        std::unique_ptr<gguf_context,decltype(&gguf_free)> meta(
            gguf_init_from_file(path,{true,&ctx}),gguf_free);
        std::unique_ptr<ggml_context,decltype(&ggml_free)> tensors(ctx,ggml_free);
        if(!meta||!ctx)throw std::runtime_error("cannot read Qwen3.5-4B MTP head");
        std::ifstream file(path,std::ios::binary);
        file.exceptions(std::ios::badbit|std::ios::failbit);
        auto seek=[&](string name,ggml_type type,int k,int n){
            name="blk.32."+name+".weight";
            auto t=ggml_get_tensor(ctx,name.c_str());
            if(!t||t->type!=type||t->ne[0]!=k||t->ne[1]!=n||ggml_nelements(t)!=k*n)
                throw std::runtime_error("invalid MTP tensor "+name);
            auto id=gguf_find_tensor(meta.get(),name.c_str());
            file.seekg(gguf_get_data_offset(meta.get())+gguf_get_tensor_offset(meta.get(),id));
        };
        auto norm=[&](string key,int k=K){
            seek(key,GGML_TYPE_F32,k,1);
            auto v=alloc(k*4);
            file.read((char*)v.contents,k*4);
            // GGUF has already added the 1 that our RMS kernel applies.
            for(int i=0;i<k;i++)((float*)v.contents)[i]-=1;
            return v;
        };
        auto matrix=[&](Matrix &m,int k,int n,std::initializer_list<string> names){
            m.k=k;m.n=n*names.size();m.levels=alloc(m.n*k*2);
            auto p=(char*)m.levels.contents;
            for(auto &name:names){
                seek(name,GGML_TYPE_BF16,k,n);
                file.read(p,n*k*2);p+=n*k*2;
            }
        };
        enorm=norm("nextn.enorm");hnorm=norm("nextn.hnorm");
        outnorm=norm("nextn.shared_head_norm");
        matrix(eh,K*2,K,{"nextn.eh_proj"});
        auto &l=block;
        l.history=alloc(CTX*8*headBytes());
        l.pre=norm("attn_norm");l.post=norm("post_attention_norm");
        l.a=norm("attn_q_norm",256);l.b=norm("attn_k_norm",256);
        matrix(l.up,K,9216,{"ffn_up","ffn_gate"});
        matrix(l.down,9216,K,{"ffn_down"});
        matrix(l.out,4096,K,{"attn_output"});
        l.in.k=K;l.in.n=10240;l.in.levels=alloc(l.in.n*K*2);
        auto p=(char*)l.in.levels.contents;
        seek("attn_q",GGML_TYPE_BF16,K,8192);
        for(int h=0;h<16;h++){
            file.read(p+h*256*K*2,256*K*2);
            file.read(p+(6144+h*256)*K*2,256*K*2);
        }
        seek("attn_k",GGML_TYPE_BF16,K,1024);file.read(p+4096*K*2,1024*K*2);
        seek("attn_v",GGML_TYPE_BF16,K,1024);file.read(p+5120*K*2,1024*K*2);
    }
};
