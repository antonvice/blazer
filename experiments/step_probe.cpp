// Replay previously recorded target tokens. Diagnostics and normal graphs are separate.
#include "llama.h"
#include "ggml-backend.h"
#include "json.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <string_view>
using json=nlohmann::json;
using Clock=std::chrono::steady_clock;

struct Profile {
    bool active=false, dump=false, recurrent=false;
    Clock::time_point start;
    long long bytes=0;
    ggml_type down=GGML_TYPE_COUNT;
    std::map<std::string,double> ms;
    std::map<std::string,int> counts;
    std::map<std::string,long long> weights;
    static bool visit(ggml_tensor *t,bool ask,void *opaque){
        auto &p=*static_cast<Profile *>(opaque);
        if(!p.active)return false;
        std::string_view name=t->name;
        auto has=[&](const char *key){return name.find(key)==0;};
        if(ask){
            if(p.dump && (t->op==GGML_OP_MUL_MAT || t->op==GGML_OP_GATED_DELTA_NET || has("l_out-")))
                fprintf(stderr,"STEP_NODE %s %s %s %s %lld %lld\n",t->name,ggml_op_name(t->op),
                    t->src[0]->name,ggml_type_name(t->src[0]->type),(long long)t->src[0]->ne[0],(long long)t->src[0]->ne[1]);
            if(t->op==GGML_OP_MUL_MAT){
                p.bytes+=ggml_nbytes(t->src[0]);
                if(has("ffn_out-"))p.down=t->src[0]->type;
            }
        }
        const char *group=nullptr;
        if(has("conv_output_silu-"))group="input + conv";
        if(has("z-") && t->op==GGML_OP_MUL_MAT)group="gate + controls";
        if(t->op==GGML_OP_GATED_DELTA_NET)group="delta";
        if(has("attn_residual-"))group=p.recurrent?"output + residual":"attention";
        if(has("ffn_swiglu-"))group="gate + up";
        if(has("l_out-")){
            if(p.down!=GGML_TYPE_Q4_K && p.down!=GGML_TYPE_Q6_K)throw std::runtime_error("unrecognized down projection");
            group=p.down==GGML_TYPE_Q4_K?"down q4":"down q6";
        }
        if(name=="result_output")group="head";
        if(!group || ask)return group!=nullptr;
        if(t->op==GGML_OP_GATED_DELTA_NET)p.recurrent=true;
        if(has("attn_residual-"))p.recurrent=false;
        auto end=Clock::now();
        p.ms[group]+=std::chrono::duration<double,std::milli>(end-p.start).count();
        p.counts[group]++;
        p.weights[group]+=p.bytes;
        p.bytes=0;
        p.start=end;
        return true;
    }
};

int main(int argc,char **argv)try{
    if(argc<5)throw std::runtime_error("step_probe MODEL STEPS MODE OUTPUT_DIR [CHOICES...] < request.json");
    const int steps=std::stoi(argv[2]);
    const std::string mode=argv[3],path=argv[4];
    const bool profile=mode=="profile" || mode=="screen";
    json input;
    std::cin>>input;
    auto prompt=input.at("prompt").get<std::vector<llama_token>>();
    auto tokens=input.at("tokens").get<std::vector<llama_token>>();
    if(steps<1 || prompt.empty() || int(tokens.size())<=steps)throw std::runtime_error("insufficient tokens");
    ggml_backend_load_all();
    llama_backend_init();
    ggml_backend_dev_t devices[]={ggml_backend_dev_by_name("MTL0"),nullptr};
    if(!devices[0])throw std::runtime_error("Metal unavailable");
    auto mp=llama_model_default_params();
    mp.devices=devices;
    mp.n_gpu_layers=999;
    auto model=llama_model_load_from_file(argv[1],mp);
    if(!model)throw std::runtime_error("model failed");
    const int vocab=llama_vocab_n_tokens(llama_model_get_vocab(model));
    auto cp=llama_context_default_params();
    cp.n_ctx=4096;
    cp.n_threads=cp.n_threads_batch=4;
    cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_ENABLED;
    struct Run{
        Profile times;
        llama_context *ctx;
        llama_pos pos=0;
        std::string choice;
    };
    // Each arm has its own cache and repeats the same forced sequence. Switch
    // only after llama_get_logits_ith has synchronized the previous graph.
    int count=std::max(1,argc-5);
    std::vector<Run> runs(count);
    for(int j=0;j<count;j++){
        auto &r=runs[j];
        if(argc>5){
            r.choice=argv[5+j];
            if(r.choice.size()!=7)throw std::runtime_error("invalid choice");
            setenv("LAB_SOLO",r.choice.c_str(),1);
        }
        if(profile){cp.cb_eval=Profile::visit;cp.cb_eval_user_data=&r.times;}
        r.ctx=llama_init_from_model(model,cp);
        if(!r.ctx)throw std::runtime_error("context failed");
    }
    for(int i=0;i<=steps;i++){
      for(int j=0;j<count;j++){
        int idx=(j+i)%count;
        if(count>2 && (i/count)%2)idx=count-1-idx;
        auto &r=runs[idx];
        auto &profileData=r.times;
        auto *ctx=r.ctx;
        auto &pos=r.pos;
        if(!r.choice.empty())setenv("LAB_SOLO",r.choice.c_str(),1);
        auto batch=llama_batch_ext_init(ctx);
        if(!batch)throw std::runtime_error("batch creation");
        int n=i?1:int(prompt.size());
        for(int j=0;j<n;j++){
            int id=llama_batch_ext_add_token(batch,0,i?tokens[i-1]:prompt[j]);
            if(id<0||!llama_batch_ext_set_pos(batch,id,&pos))throw std::runtime_error("batch");
            ++pos;
        }
        if(!llama_batch_ext_set_output_logits(batch,n-1,true))throw std::runtime_error("output");
        profileData={};
        profileData.active=i>0;
        profileData.dump=i==1;
        auto start=profileData.start=Clock::now();
        if(llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,batch))throw std::runtime_error("decode");
        auto logits=llama_get_logits_ith(ctx,-1);
        double ms=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
        if(!logits || !std::all_of(logits,logits+vocab,[](float x){return std::isfinite(x);}))
            throw std::runtime_error("invalid logits");
        int id=std::max_element(logits,logits+vocab)-logits;
        if(id!=tokens[i])throw std::runtime_error("greedy disagreement at "+std::to_string(i));
        json result={{"task",input["task"]},{"i",i},{"token",id},{"ms",ms}};
        if(argc>5){result["choice"]=r.choice;result["order"]=j;}
        if(profile && i){
            result["groups"]=profileData.ms;
            result["calls"]=profileData.counts;
            result["bytes"]=profileData.weights;
        }
        if(mode=="save" || mode=="check"){
            const auto file=path+"/"+std::to_string(i)+".f32";
            if(mode=="save"){
                if(!std::ofstream(file,std::ios::binary).write((const char*)logits,vocab*sizeof(float)))
                    throw std::runtime_error("reference write");
            }else{
                std::vector<float> ref(vocab);
                if(!std::ifstream(file,std::ios::binary).read((char*)ref.data(),vocab*sizeof(float)))
                    throw std::runtime_error("reference read");
                double e=0,norm=0,peak=0;
                for(int j=0;j<vocab;j++){
                    double diff=double(logits[j])-ref[j];
                    e+=diff*diff;
                    norm+=double(ref[j])*ref[j];
                    peak=std::max(peak,std::abs(diff));
                }
                result["relative_l2"]=std::sqrt(e/norm);
                result["peak"]=peak;
                if(!(norm>0 && e<1e-6*norm))throw std::runtime_error("logit error");
            }
        }
        std::cout<<result.dump()<<"\n";
        llama_batch_ext_free(batch);
      }
    }
    for(auto &r:runs)llama_free(r.ctx);
    llama_model_free(model);
    llama_backend_free();
}catch(const std::exception &e){
    std::cerr<<e.what()<<"\n";
    return 1;
}
