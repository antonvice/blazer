// Offline harness only. Replay the IDs actually consumed by Uzu, ignoring our own predictions.
#define LAB_REPLAY
#include "trellis.mm"
#include <filesystem>
namespace fs=std::filesystem;
struct Frame{
    fs::path tokens,logits;
    std::vector<fs::path> conv,state;
};
static std::vector<Frame> frames(const char *dir){
    std::map<int,fs::path> files;
    for(auto &e:fs::directory_iterator(dir)){
        string name=e.path().filename();
        if(isdigit(name[0]))files[std::stoi(name)]=e.path();
    }
    std::vector<Frame> f;
    for(auto &[i,p]:files){
        string name=p.filename();
        if(name.ends_with("InputEmbeddingLookup-token_ids")){f.emplace_back();f.back().tokens=p;}
        else if(name.ends_with("ConvScan-state_out")||name.ends_with("ConvUpdate-state"))f.back().conv.push_back(p);
        else if(name.ends_with("Prefill-state")||name.ends_with("DeltaNetUpdate-state")||name.ends_with("OutputAndState-state"))f.back().state.push_back(p);
        else if(name.ends_with("GemmTrellisDecode-output")&&fs::file_size(p)==2*N)f.back().logits=p;
    }
    if(f.empty())throw std::runtime_error("missing trace");
    return f;
}
template<class T>static std::vector<T> read(const fs::path &p,size_t n){
    std::vector<T> v(n);
    if(p.empty()||fs::file_size(p)!=n*sizeof(T)||!std::ifstream(p,std::ios::binary).read((char*)v.data(),n*sizeof(T)))
        throw std::runtime_error("invalid reference "+p.string());
    return v;
}
struct ErrorStats{
    size_t n=0;
    float peak=0;
    int first=-1;
    double sum=0;
    void add(float a,float b,int layer){
        if(!std::isfinite(a)||!std::isfinite(b))throw std::runtime_error("nonfinite");
        if(a==b)return;
        if(!n++)first=layer;
        float d=std::abs(a-b);
        peak=std::max(peak,d);sum+=double(d)*d;
    }
    Json report(int size)const{return {{"bad",n},{"first",first},{"max",peak},{"rms",sqrt(sum/size)}};}
};
static void replay(Run &run,const char *dir){
    auto a=frames(dir);
    int batch=getenv("LAB_TILE")?std::stoi(getenv("LAB_TILE")):32;
    if(batch<1||batch>(layered?CTX:lean?B:32))throw std::runtime_error("bad tile");
    run.pos=0;
    for(auto &l:run.layers)if(l.recurrent){
        memset(l.ssm.contents,0,l.ssm.length);memset(l.history.contents,0,l.history.length);
    }
    for(int step=0;step<a.size();step++)@autoreleasepool{
        auto &f=a[step];
        auto ids=read<int>(f.tokens,fs::file_size(f.tokens)/4);
        int n=ids.size();
        if(!step)run.promptSize=n;
        if(n<1||(step&&n!=1)||run.pos+n>CTX||f.conv.size()!=24||f.state.size()!=24||
           std::any_of(ids.begin(),ids.end(),[](int i){return i<0||i>=N;}))throw std::runtime_error("invalid frame "+std::to_string(step));
        int predicted=-1;
        for(int i=0;i<n;i+=batch)predicted=run.step(ids.data()+i,std::min(batch,n-i),i+batch>=n);
        ErrorStats conv,state,logits;
        for(int i=0,j=0;i<32;i++)if(run.layers[i].recurrent){
            auto &l=run.layers[i];
            auto x=read<float>(f.conv[j],8192*3),y=read<float>(f.state[j++],128*128*32);
            for(int t=0;t<x.size();t++)conv.add(ptr(l.history)[t/3*4+t%3],x[t],i);
            auto s=ptr(l.ssm);
            if(memcmp(s,y.data(),l.ssm.length))
                for(int t=0;t<y.size();t++)state.add(s[t],y[t],i);
        }
        auto ref=read<uint16_t>(f.logits,N);
        int best=0;
        for(int j=0;j<N;j++){
            float v=std::bit_cast<float>(unsigned(ref[j])<<16);
            if(v>std::bit_cast<float>(unsigned(ref[best])<<16))best=j;
            logits.add(bf(ptr(run.logits)[j]),v,32);
        }
        int actual=step+1<a.size()?read<int>(a[step+1].tokens,1)[0]:-1;
        std::cout<<Json{{"task",fs::path(dir).filename().string()},{"step",step},{"pos",run.pos},{"input",step?ids[0]:-1},
            {"predicted",predicted},{"uzu",actual},{"argmax",best},{"conv",conv.report(24*8192*3)},
            {"state",state.report(24*128*128*32)},{"logits",logits.report(N)}}.dump()<<std::endl;
        if(getenv("LAB_STOP")&&step>=std::stoi(getenv("LAB_STOP")))break;
    }
}
int main(int argc,char **argv)try{@autoreleasepool{
    gpu=MTLCreateSystemDefaultDevice();
    if(!gpu||!kv8||argc<2)throw std::runtime_error("need GPU, LAB_KV8 and trace directories");
    direct=lean||getenv("LAB_QTIP");
    Tape tape(".cache/uzu/split/model.safetensors");
    Run run(tape);
    run.useSME=smeEnabled;
    if(lean)run.rows=14;
    if(getenv("LAB_PACKED_ROWS"))run.rows=std::stoi(getenv("LAB_PACKED_ROWS"));
    if(getenv("LAB_CPU_ROWS"))run.cpuRows=std::stoi(getenv("LAB_CPU_ROWS"));
    if((lean&&run.rows!=14)||(run.rows!=2&&(!direct||run.rows<11||run.rows>14))||run.cpuRows<0||run.cpuRows>=18432||run.cpuRows%16)
        throw std::runtime_error("invalid replay configuration");
    for(int i=1;i<argc;i++)replay(run,argv[i]);
}}catch(const std::exception &e){std::cerr<<e.what()<<'\n';return 1;}
