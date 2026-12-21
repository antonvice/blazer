// Split only at operator groups. A callback forces synchronization and can disable fusion.
#include "llama.h"
#include "ggml-backend.h"
#include "json.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <map>
#include <string_view>
using json=nlohmann::json;
using Clock=std::chrono::steady_clock;

struct Profile {
    Clock::time_point last;
    std::map<std::string,double> ms;
    std::map<std::string,int> count;
    static bool visit(ggml_tensor *t,bool ask,void *arg) {
        auto &p=*static_cast<Profile*>(arg);
        std::string_view n=t->name;
        auto is=[&](const char *s){return n.find(s)==0;};
        const char *label=nullptr;
        if(is("conv_output_silu-")) label="recurrent input";
        if(t->op==GGML_OP_GATED_DELTA_NET) label="delta";
        if(is("attn_residual-")) label=p.count["delta"]>p.count["recurrent output"]?"recurrent output":"attention";
        if(is("ffn_swiglu-")) label="gate up activation";
        if(is("l_out-")) label="down residual";
        if(n=="result_output") label="vocabulary";
        if(!label) return false;
        if(ask){
            if(t->op==GGML_OP_GATED_DELTA_NET && !p.count["delta"]){
                for(int i=0;i<10 && t->src[i];i++){
                    auto *a=t->src[i];
                    std::cerr<<"SRC "<<i<<" "<<a->name<<" "<<json(a->ne)<<" "<<json(a->nb)<<"\n";
                }
            }
            return true;
        }
        auto now=Clock::now();
        p.ms[label]+=std::chrono::duration<double,std::milli>(now-p.last).count();
        p.count[label]++;
        p.last=now;
        return true;
    }
};
int main(int argc,char **argv) try {
    if(argc!=4)throw std::runtime_error("usage: profile MODEL INPUTS OUT");
    ggml_backend_load_all();
    llama_backend_init();
    ggml_backend_dev_t devices[]={ggml_backend_dev_by_name("MTL0"),nullptr};
    if(!devices[0])throw std::runtime_error("no Metal device");
    auto mp=llama_model_default_params();
    mp.devices=devices;
    mp.n_gpu_layers=999;
    auto model=llama_model_load_from_file(argv[1],mp);
    if(!model)throw std::runtime_error("load failed");
    const auto *vocab=llama_model_get_vocab(model);
    const int nv=llama_vocab_n_tokens(vocab);
    json inputs=json::parse(std::ifstream(argv[2]));
    auto dinner=inputs.at("chat").at("dinner").at("tokens").get<std::vector<llama_token>>();
    auto train=inputs.at("held").at("train").at("tokens").get<std::vector<llama_token>>();
    const std::string out=std::string(argv[3])+"/";
    std::ifstream report("results/q6/REPORT.md");
    const std::string text((std::istreambuf_iterator<char>(report)),{});
    std::vector<llama_token> doc(text.size()+16);
    if(llama_tokenize(vocab,text.data(),text.size(),doc.data(),doc.size(),false,false)<512)throw std::runtime_error("short document");
    doc.resize(512);
    std::vector<std::vector<llama_token>> prompts={dinner,train,doc};
    std::ofstream(out+"inputs.json")<<json(prompts)<<"\n";
    for(int pass=-1;pass<4;pass++){
        bool trace=pass==1||pass==2;
        Profile p;
        auto cp=llama_context_default_params();
        cp.n_ctx=4096;
        cp.n_threads=cp.n_threads_batch=4;
        cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_ENABLED;
        if(trace){cp.cb_eval=Profile::visit;cp.cb_eval_user_data=&p;}
        auto ctx=llama_init_from_model(model,cp);
        if(!ctx)throw std::runtime_error("context creation failed");
        for(int j=0;j<3;j++){
            const auto &tokens=prompts[(pass==1||pass==3)?2-j:j];
            auto batch=llama_batch_ext_init(ctx);
            llama_memory_clear(llama_get_memory(ctx),true);
            llama_synchronize(ctx);
            const int n=tokens.size();
            for(llama_pos pos=0;pos<n;pos++){
                int idx=llama_batch_ext_add_token(batch,0,tokens[pos]);
                if(idx<0||!llama_batch_ext_set_pos(batch,idx,&pos))throw std::runtime_error("batch");
            }
            if(!llama_batch_ext_set_output_logits(batch,n-1,true))throw std::runtime_error("output");
            p={};
            auto start=p.last=Clock::now();
            if(llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,batch))throw std::runtime_error("decode");
            auto *data=llama_get_logits_ith(ctx,-1);
            if(!data || !std::all_of(data,data+nv,[](float x){return std::isfinite(x);}))throw std::runtime_error("logits");
            double ms=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
            if(pass>=0){
                std::ofstream f(out+std::to_string(n)+"-"+std::to_string(pass)+".bin",std::ios::binary);
                f.write((char*)data,nv*sizeof(float));
                if(!f)throw std::runtime_error("save logits");
                std::cout<<json{{"pass",pass},{"n",n},{"trace",trace},{"ms",ms},{"groups",p.ms},{"calls",p.count},
                                {"id",std::max_element(data,data+nv)-data}}<<std::endl;
            }
            llama_batch_ext_free(batch);
        }
        llama_free(ctx);
    }
    llama_model_free(model);
    llama_backend_free();
} catch(const std::exception &e){
    std::cerr<<e.what()<<'\n';
    return 1;
}
