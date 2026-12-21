// Whole-model column sweep. Each measurement streams every projection once.
// The reference worker and all variants share one set of compressed matrices.
#define LAB_REPLAY
#include "trellis.mm"
int main(int argc,char **argv)try{@autoreleasepool{
    if(argc<4)throw std::runtime_error("usage: sweep DIR ROUNDS VARIANTS...");
    lean=kv8=direct=experiment=true;
    setenv("LAB_FFN","7",1);setenv("LAB_ROW_REUSE","15",1);
    gpu=MTLCreateSystemDefaultDevice();
    Tape tape(".cache/uzu/split/model.safetensors");
    Run run(tape);
    run.count=1;
    auto table=alloc(8*65536);
    memcpy(table.contents,run.lut.contents,2*65536);
    for(int i=0;i<65536;i++){
        ((uint16_t*)table.contents)[65536+i]=levels(i);
        ((uint32_t*)table.contents)[65536+i]=levels(i);
    }
    run.lut=table;
    std::vector<string> variants(argv+3,argv+argc);
    std::map<string,Pipeline> kernels;
    for(auto &name:variants)for(string code:{"26","48","46","47"})for(char prefix:string("wx")){
        string key=prefix+code;
        if(name.starts_with("base"))kernels[name+key]=run.pipes.at(key);
        else kernels[name+key]=pipeline([NSString stringWithFormat:@"%s/%s%s.metallib",argv[1],name.substr(0,name.find("-")).c_str(),key.c_str()]);
    }
    std::map<string,std::vector<Matrix*>> groups;
    for(auto &l:run.layers)for(auto [key,m]:std::initializer_list<std::pair<string,Matrix*>>{
        {"in",&l.in},{"up",&l.up}})
        groups[key+m->op.substr(1)].push_back(m);
    groups["head26"]={&run.head};
    std::map<string,Buffer> refs;
    for(auto &[name,g]:groups)refs[name]=alloc(g.size()*g[0]->n*4);
    Buffer out=alloc(4*1024*1024);
    for(int j=0;j<9216;j++)((int8_t*)run.q.contents)[j]=(j*73+j/127)%255-127;
    ptr(run.meta)[0]=0.0137;ptr(run.meta)[1]=-2.91;
    for(int pass=-1;pass<std::stoi(argv[2]);pass++){
        for(auto &[label,g]:groups)@autoreleasepool{
            for(auto &name:variants)@autoreleasepool{
                bool gate=label.starts_with("up");
                string key=(gate?"x":"w")+g[0]->op.substr(1);
                int n=g[0]->n/(gate?2:1);
                auto cmd=[run.queue commandBuffer];
                run.enc=[cmd computeCommandEncoder];
                for(int j=0;j<g.size();j++){
                    auto &m=*g[j];
                    run.pipes[key]=kernels.at(name+key);
                    auto codes=m.tape;
                    run.bind(key.c_str(),{codes,run.q,m.scales,run.meta,out},true);
                    run.arg(4,out.gpuAddress+4*n*j);
                    run.arg(5,m.k);run.arg(6,m.level);run.arg(7,m.stride);
                    [run.enc useResource:run.lut usage:MTLResourceUsageRead];run.arg(8,run.lut.gpuAddress);
                    auto split=name.find("-");
                    int group=split==string::npos?(label=="head26"?128:32):std::stoi(name.substr(split+1));
                    run.launch(m.n*4,group);
                }
                [run.enc endEncoding];[cmd commit];[cmd waitUntilCompleted];
                if(cmd.error)throw std::runtime_error(cmd.error.localizedDescription.UTF8String);
                size_t len=4*n*g.size();
                if(name=="base"&&pass==-1)memcpy(refs[label].contents,out.contents,len);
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
