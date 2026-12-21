// One set of weights, separate histories. Alternate AB/BA at each token.
// Byte comparisons run outside the timers. Feed exactly the same greedy IDs.
#define LAB_REPLAY
#include "worker.mm"
struct OtherState {
    std::array<Buffer,32> history,ssm;
    Buffer logits=alloc(N*4),winner=alloc(4);
    id<MTLCommandBuffer> prepared=nil;
    OtherState(Run &r){
        for(int i=0;i<32;i++){
            auto &l=r.layers[i];
            history[i]=alloc(l.history.length);
            if(l.recurrent){
                ssm[i]=alloc(l.ssm.length);
                memset(history[i].contents,0,history[i].length);
                memset(ssm[i].contents,0,ssm[i].length);
            }
        }
    }
    void exchange(Run &r){
        for(int i=0;i<32;i++){
            auto &l=r.layers[i];
            std::swap(l.history,history[i]);
            if(l.recurrent)std::swap(l.ssm,ssm[i]);
        }
        std::swap(r.logits,logits);std::swap(r.winner,winner);std::swap(r.prepared,prepared);
    }
    void compare(Run &r){
        if(memcmp(logits.contents,r.logits.contents,N*4))throw std::runtime_error("logits differ");
        for(int i=0;i<32;i++){
            auto &l=r.layers[i];
            size_t n=l.recurrent?l.history.length:r.pos*8*headBytes();
            if(memcmp(history[i].contents,l.history.contents,n))throw std::runtime_error("history "+std::to_string(i));
            if(l.recurrent&&memcmp(ssm[i].contents,l.ssm.contents,l.ssm.length))throw std::runtime_error("SSM "+std::to_string(i));
        }
    }
};
int main() try {
    @autoreleasepool{
        gpu=MTLCreateSystemDefaultDevice();
        if(!gpu)throw std::runtime_error("Metal required");
        setenv("LAB_MLX",".cache/bench001/mlx4",1);
        setenv("LAB_AFFINE_FAST","1",1);
        lean=direct=true;
        Tape tape(".cache/bench001/mlx4/model.safetensors");
        Run r(tape);
        int chat=0;
        for(string line;std::getline(std::cin,line);chat++)@autoreleasepool{
            auto job=Json::parse(line);
            auto ids=job.at("ids").get<std::vector<int>>(),tokens=job.at("tokens").get<std::vector<int>>();
            if(ids.empty()||ids.size()>B||tokens.empty()||ids.size()+tokens.size()>CTX)
                throw std::runtime_error("bad test length");
            for(auto id:ids)if(id<0||id>=N)throw std::runtime_error("invalid input token");
            OtherState other(r);
            r.prepared=nil;
            for(auto &l:r.layers)if(l.recurrent){
                memset(l.history.contents,0,l.history.length);memset(l.ssm.contents,0,l.ssm.length);
            }
            r.promptSize=ids.size();r.lastDecode=ids.size()+tokens.size()-1;
            bool active=false;
            for(int i=0;i<tokens.size();i++){
                Json row={{"chat",chat},{"step",i},{"first",i%2?"new":"old"}};
                for(int j=0;j<2;j++){
                    bool fast=(i+j)%2;
                    if(active!=fast){other.exchange(r);active=fast;}
                    r.packed4=r.overlap=fast;r.gpuMs=0;
                    r.pos=i?ids.size()+i-1:0;
                    auto start=Clock::now();
                    int tok=i?r.step(&tokens[i-1],1,true):r.step(ids.data(),ids.size(),true);
                    double ms=Ms(Clock::now()-start).count();
                    if(tok!=tokens[i])throw std::runtime_error("unexpected token "+std::to_string(i));
                    row[fast?"new":"old"]={{"ms",ms},{"gpu",r.gpuMs}};
                }
                other.compare(r);
                std::cout<<row.dump()<<std::endl;
            }
        }
    }
}catch(const std::exception &e){std::cerr<<e.what()<<'\n';return 1;}
