// Replay the actual Mojo lookup drafter. One hypothetical verification costs
// one ordinary decode step regardless of draft length. No draft overhead.
#include "llama.h"
#include "json.hpp"
#include <fstream>
#include <iostream>
using Json=nlohmann::json;
extern "C" size_t lab_draft(const llama_token *, size_t, llama_token, size_t, size_t, llama_token *);
int main(){
    llama_log_set([](ggml_log_level,const char*,void*){},nullptr);
    auto params=llama_model_default_params();params.vocab_only=true;
    auto model=llama_model_load_from_file(".cache/models/Qwen3.5-4B-Q4_K_M.gguf",params);
    if(!model)return 1;
    auto source=Json::parse(std::ifstream("research/uzu-early/sources.json"));
    auto prompts=Json::parse(std::ifstream(".cache/uzu/early/"+source.at("sha256").get<std::string>()+".json"));
    for(std::string line;std::getline(std::cin,line);){
        auto r=Json::parse(line);
        if(r.at("arm")!="old"||!r.contains("index"))continue;
        auto index=r.at("index").get<int>();
        auto p="<|im_start|>user\n"+prompts.at(std::to_string(index)).get<std::string>()+
            "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
        llama_token ids[1024],draft[16];
        int n=llama_tokenize(llama_model_get_vocab(model),p.data(),p.size(),ids,1024,false,true);
        auto reply=r.at("tokens").get<std::vector<llama_token>>();
        if(n<=0||n!=r.at("input")||n+reply.size()>1024||reply.empty())return 2;
        std::copy(reply.begin(),reply.end(),ids+n);
        for(int minimum:{2,3}){
            int steps=0,trials=0,proposed=0,hits=0;
            for(int i=n;i<n+reply.size()-1;){
                int k=lab_draft(ids,i,ids[i],minimum,16,draft);
                if(k>0)trials++;
                k=std::min(k,n+int(reply.size())-1-i);
                int same=0;
                while(same<k&&draft[same]==ids[i+1+same])same++;
                proposed+=k;hits+=same;steps++;i+=same+1;
            }
            std::cout<<Json{{"index",index},{"minimum",minimum},{"steps",reply.size()-1},{"ideal",steps},
                {"trials",trials},{"proposed",proposed},{"accepted",hits}}.dump()<<'\n';
        }
    }
    llama_model_free(model);
}
