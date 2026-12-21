// Whole-model column sweep. Each measurement streams every projection once.
// The reference worker and all variants share one set of compressed matrices.
#define LAB_REPLAY
#include "trellis.mm"
int main(int argc,char **argv)try{@autoreleasepool{
    if(argc<4)throw std::runtime_error("usage: sweep DIR ROUNDS VARIANTS...");
    lean=kv8=direct=experiment=true;
    setenv("LAB_FFN","7",1);
    gpu=MTLCreateSystemDefaultDevice();
    Tape tape(".cache/uzu/split/model.safetensors");
    Run run(tape);
    run.count=1;
    std::vector<string> variants(argv+3,argv+argc);
    std::map<string,Pipeline> kernels;
    for(auto &name:variants)for(string code:{"26","48","46","47"})for(char prefix:string("icv")){
        string key=prefix+code;
        if(name=="old")kernels[name+key]=run.pipes.at(key);
        else kernels[name+key]=pipeline([NSString stringWithFormat:@"%s/%s%s.metallib",argv[1],name.c_str(),key.c_str()]);
    }
    std::map<string,std::vector<Matrix*>> groups;
    for(auto &l:run.layers)for(auto [key,m]:std::initializer_list<std::pair<string,Matrix*>>{
        {"in",&l.in},{"up",&l.up},{"out",&l.out},{"down",&l.down}})
        groups[key+m->op.substr(1)].push_back(m);
    groups["head26"]={&run.head};
    std::map<string,Buffer> refs;
    for(auto &[name,g]:groups)refs[name]=alloc(g.size()*g[0]->n*4);
    Buffer out=alloc(4*1024*1024);
    for(int j=0;j<9216;j++)((int8_t*)run.q.contents)[j]=(j*73+j/127)%255-127;
    ptr(run.meta)[0]=0.0137;ptr(run.meta)[1]=-2.91;
    std::map<Matrix*,Buffer> aligned;
    if(getenv("LAB_ALIGN"))for(auto &[key,g]:groups)for(auto m:g){
        auto b=alloc(size_t(m->n)*m->k/2);
        auto dst=(uint16_t*)b.contents;
        auto src=(const uint8_t*)m->tape.contents;
        int bits=m->op[2]-'0';
        dispatch_apply(m->n/16,DISPATCH_APPLY_AUTO,^(size_t tile){
            for(int r=tile*16;r<(tile+1)*16;r++){
                auto p=src+r*m->stride;
                for(int c=0;c<m->k;c+=16){
                    auto t=dst+(r*m->k+c)/4;
                    if(m->op=="q26")memcpy(t,p+(m->k-c-16)*3/8,8);
                    else for(int j=0;j<4;j++){
                        int bit=c/64*(16+15*bits)+(15-c%64/4-j)*bits;
                        uint32_t x;memcpy(&x,p+bit/8,4);t[j]=x>>(bit&7);
                    }
                }
            }
        });
        aligned[m]=b;
    }
    for(int pass=-1;pass<std::stoi(argv[2]);pass++){
        for(auto &[label,g]:groups)@autoreleasepool{
            for(auto &name:variants)@autoreleasepool{
                bool gate=label.starts_with("up");
                string key=(gate?"c":g[0]->k==K?"i":"v")+g[0]->op.substr(1);
                int n=g[0]->n/(gate?2:1);
                auto cmd=[run.queue commandBuffer];
                run.enc=[cmd computeCommandEncoder];
                for(int j=0;j<g.size();j++){
                    auto &m=*g[j];
                    run.pipes[key]=kernels.at(name+key);
                    auto codes=name.starts_with("wide")?aligned.at(&m):m.tape;
                    run.bind(key.c_str(),{codes,run.q,m.scales,run.meta,out},true);
                    run.arg(4,out.gpuAddress+4*n*j);
                    run.arg(5,m.k);run.arg(6,m.level);run.arg(7,m.stride);
                    [run.enc useResource:run.lut usage:MTLResourceUsageRead];run.arg(8,run.lut.gpuAddress);
                    int rows=name.find("maxrows")!=string::npos?16:name.find("big")!=string::npos?8:name.find("narrow")!=string::npos?2:4;
                    int group=name.ends_with("tiny")?32:name.ends_with("small")?64:128;
                    run.launch(m.n*32/rows,group);
                }
                [run.enc endEncoding];[cmd commit];[cmd waitUntilCompleted];
                if(cmd.error)throw std::runtime_error(cmd.error.localizedDescription.UTF8String);
                size_t len=4*n*g.size();
                if(name=="old"&&pass==-1)memcpy(refs[label].contents,out.contents,len);
                if(memcmp(refs[label].contents,out.contents,len))throw std::runtime_error("mismatch "+label+" "+name);
                if(pass>=0)std::cout<<Json{{"pass",pass},{"variant",name},{"op",label},{"ms",1e3*(cmd.GPUEndTime-cmd.GPUStartTime)},{"rows",n*g.size()},{"bytes",g.size()*g[0]->stride*g[0]->n}}.dump()<<'\n';
            }
        }
        if(pass>=0){
            std::reverse(variants.begin(),variants.end());
            if(pass%2)std::rotate(variants.begin(),variants.begin()+1,variants.end());
        }
    }
}}catch(const std::exception &e){std::cerr<<e.what()<<'\n';return 1;}
