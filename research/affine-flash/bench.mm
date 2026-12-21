// Measure dispatches on identical, deterministic, nonzero BF16 data.
// A complete attention call includes the gate, but excludes appendKV.
#define LAB_REPLAY
#include "probe.mm"
#include <random>

int main()try{@autoreleasepool{
    gpu=MTLCreateSystemDefaultDevice();
    if(!gpu)throw std::runtime_error("Metal required");
    setenv("LAB_MLX",".cache/bench001/mlx4",1);
    lean=direct=true;
    Run r;
    for(auto op:{"scores","values"})
        r.pipes[op]=pipeline([NSString stringWithFormat:@".cache/affine-long/%s.metallib",op]);
    for(NSString *op in @[@"causal",@"gateAttention"])
        r.pipes[op.UTF8String]=pipeline(@".cache/affine-long/long.metallib",op);
    std::mt19937 rng(571);
    auto randbf=[&]{return bf((int(rng()%4096)-2048)/1024.f);};
    for(auto b:{r.temp,r.query})
        for(size_t i=0;i<b.length/4;i++)ptr(b)[i]=randbf();
    auto kv=alloc(maxContext*4096);
    for(size_t i=0;i<kv.length/2;i++)((uint16_t*)kv.contents)[i]=std::bit_cast<uint32_t>(randbf())>>16;
    r.scores=alloc(size_t(128)*16*maxContext*4);
    auto ref=alloc(128*4096*4);
    auto timed=[&](auto f){
        r.beginGPU();f();r.finishGPU();
        return 1000*(r.cmd.GPUEndTime-r.cmd.GPUStartTime);
    };
    for(auto op:{"flash","split","merge","strip","nativeStrip","cachedStrip","finish"})
        r.pipes[op]=pipeline([NSString stringWithFormat:@".cache/affine-flash/%s.metallib",op]);
    auto partial=alloc(32*128*16*260*4);
    for(auto [offset,m]:std::vector<std::pair<int,int>>{{0,8},{17,31},{63,33},{0,128},{1920,128},{8064,128},{32640,128},{65408,128},{66525,35}})@autoreleasepool{
        int width=(offset+m+31)&~31;
        r.pos=offset;r.count=m;
        auto product=[&](const char *op,Buffer x,Buffer out,int cols){
            r.bind(op,{x,kv,out},true,2);r.arg(3,width);r.arg(4,m);
            [r.enc dispatchThreads:MTLSizeMake(cols,(m+31)/32,16) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
        };
        auto gate=[&]{r.bind("gateAttention",{r.temp,r.mix});r.launch(4096*m);};
        auto call=[&](const string &op){
            if(op=="old")return r.attendBatch(kv);
            if(op=="flash"){
                r.bind("flash",{r.query,kv,r.mix},true,2);
                r.arg(3,offset);r.arg(4,m);r.launch(512*((m+7)/8));
            }else if(op[0]=='s'||op[0]=='n'||op[0]=='c'){
                int parts=std::stoi(op.substr(1));
                r.bind(op[0]=='c'?"cachedStrip":op[0]=='n'?"nativeStrip":"strip",{r.query,kv,partial},true,2);
                r.arg(3,offset);r.arg(4,m);r.arg(5,parts);
                [r.enc dispatchThreads:MTLSizeMake(128*((m+7)/8),4,parts) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
                r.bind("finish",{partial,r.mix},true,1);r.arg(2,m*16);r.arg(3,parts);r.launch(m*512);
            }else{
                const int parts=std::stoi(op);
                product("scores",r.query,r.scores,width);
                r.bind("causal",{r.scores});r.arg(1,width);r.arg(2,offset);r.launch(m*4096,256);
                r.bind("split",{r.scores,kv,partial},true,2);
                r.arg(3,width);r.arg(4,m);r.arg(5,parts);
                [r.enc dispatchThreads:MTLSizeMake(256,(m+31)/32,16*parts) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
                r.bind("merge",{partial,r.mix},true,1);r.arg(2,m*4096);r.arg(3,parts);r.launch(m*1024);
            }
            gate();
        };
        auto error=[&]{
            double diff=0,total=0;
            for(int i=0;i<m*4096;i++){
                double a=ptr(ref)[i],d=ptr(r.mix)[i]-a;
                diff+=d*d;total+=a*a;
            }
            double result=sqrt(diff/total);
            if(!(result<.005))throw std::runtime_error("relative error "+std::to_string(result));
            return result;
        };
        Json row={{"offset",offset},{"q",m},{"kv",offset+m}};
        std::vector<string> order={"old","flash","s1"};
        if(offset>=1024)order.insert(order.end(),{"s4","s16","s32","32"});
        if(getenv("LAB_MIXED"))order=offset>=1024?std::vector<string>{"old","s16","n16","n32"}:std::vector<string>{"old","s1","n1"};
        if(getenv("LAB_CACHE_Q"))order=offset>=1024?std::vector<string>{"old","n32","c16","c32"}:std::vector<string>{"old","n1","c1"};
        for(auto &op:order){
            timed([&]{call(op);});
            if(op=="old")memcpy(ref.contents,r.mix.contents,m*4096*4);
            else row["relative_l2"][op]=error();
        }
        int repeats=m==128?int(order.size())*(getenv("LAB_MIXED")?2:1):1;
        for(int i=0;i<repeats;i++){
            for(auto &op:order)row["ms"][op].push_back(timed([&]{call(op);}));
            std::rotate(order.begin(),order.begin()+1,order.end());
        }
        row["qk"]=timed([&]{product("scores",r.query,r.scores,width);});
        row["softmax"]=timed([&]{r.bind("causal",{r.scores});r.arg(1,width);r.arg(2,offset);r.launch(m*4096,256);});
        row["pv"]=timed([&]{product("values",r.scores,r.mix,256);gate();});
        std::cout<<row.dump()<<std::endl;
    }
}}catch(const std::exception &e){std::cerr<<e.what()<<std::endl;return 1;}
