// Compare both target rows with ordinary one-token calls on identical inputs.
// The wrong draft is forced to exercise rollback independent of model accuracy.
#define LAB_REPLAY
#include "worker.mm"
#include "trellis_prefix.h"

struct State {
    std::vector<char> bytes;
    void visit(Run &r,bool check){
        size_t off=0;int i=0;
        Prefix::buffers(r,[&](Buffer b,size_t n){
            if(b==r.logits)return;
            auto p=(char*)b.contents;
            if(!check)bytes.insert(bytes.end(),p,p+n);
            else if(off+n>bytes.size()||memcmp(bytes.data()+off,p,n))
                throw std::runtime_error("state mismatch at buffer "+std::to_string(i));
            i++;off+=n;
        });
        if(off!=bytes.size())throw std::runtime_error("state length");
    }
};

int main()try{
    @autoreleasepool{
        gpu=MTLCreateSystemDefaultDevice();
        if(!gpu)throw std::runtime_error("Metal required");
        setenv("LAB_MLX",".cache/bench001/mlx4",1);
        lean=direct=true;
        Tape tape(".cache/bench001/mlx4/model.safetensors");
        Run r(tape);
        Prefix start;
        State gold;
        std::vector<float> scores(2*N),hidden(2*K);
        int ids[CTX]={248045,846,198,9930,369,279,12515,6105,30,248046,198,248045,74455,198,248068,271,248069,271};
        r.promptSize=18;
        int next=r.step(ids,18,true);
        for(int i=0;i<16;i++){
            int base=r.pos;r.promptSize=base;
            start.save(r,ids,next);
            ids[base]=next;
            bool accept=i%2==0;
            int a=r.step(&next,1,true);
            int b=accept?a:(a+1)%N;
            ids[base+1]=b;
            auto copy=[&](int j){
                memcpy(scores.data()+j*N,r.logits.contents,N*4);
                memcpy(hidden.data()+j*K,r.norm.contents,K*4);
            };
            copy(0);
            gold.bytes.clear();
            if(!accept)gold.visit(r,false);
            int c=r.step(&b,1,true);copy(1);
            if(accept)gold.visit(r,false);
            if(start.restore(r,ids)!=next)throw std::runtime_error("restore");
            int got=r.verify(next,b);
            if(r.matched!=accept||got!=(accept?c:a)||r.pos!=base+1+accept)throw std::runtime_error("decision");
            if(memcmp(scores.data(),r.logits.contents,2*N*4))throw std::runtime_error("logits mismatch");
            if(memcmp(hidden.data(),r.norm.contents,2*K*4))throw std::runtime_error("hidden mismatch");
            gold.visit(r,true);
            next=got;
        }
        std::cout<<Json{{"accepted",r.accepted},{"rejected",r.attempts-r.accepted},{"logit_rows",2*r.attempts},
            {"logits_per_row",N},{"normalized_hidden_rows",2*r.attempts},{"state_checks",r.attempts},
            {"comparison","byte identical"}}.dump()<<std::endl;
    }
}catch(const std::exception &e){std::cerr<<e.what()<<std::endl;return 1;}
