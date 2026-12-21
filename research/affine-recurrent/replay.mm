// Replay the first four layers (three recurrent, one attention) with synthetic
// input and history. No prefix processing, token selection or vocabulary weights.
#define LAB_REPLAY
#define LAB_LEAN
#include "worker.mm"

int main()try{@autoreleasepool{
    gpu=MTLCreateSystemDefaultDevice();
    if(!gpu)throw std::runtime_error("Metal required");
    setenv("LAB_PANEL","1",1);
    setenv("LAB_STAGES","1",1);
    lean=direct=true;
    Tape tape(".cache/bench001/mlx4/model.safetensors");
    #include "../affine-flash/lean.inc"
    r.affine.reset(new Affine{tape,4});
    for(int i=0;i<4;i++)r.affine->load(r.layers[i],i);
    for(NSString *op in @[@"rms",@"residual",@"swiglu",@"conv",@"coefficients",@"recurrentGate"])
        r.pipes[op.UTF8String]=pipeline(@".cache/uzu/air/packed.metallib",op);
    r.pipes["scan"]=pipeline(@".cache/uzu/air/scan.metallib");
    r.pipes["tall"]=pipeline(@".cache/affine-flash/tall.metallib");
    r.rows=14;r.count=B;r.promptSize=65536;
    r.scores=alloc(B*16*Run::crossover*4);
    auto &history=r.layers[3].history;
    history=alloc(size_t(r.promptSize)*4096);
    auto p=(uint16_t*)history.contents;
    lab_node_builder builder{&r,nullptr};
    for(int end:{128,2048,16384,65536,65536,16384,2048}){
        for(size_t i=0;i<size_t(end)*2048;i++)p[i]=0x3e00+(i%251);
        for(int i=0;i<B*K;i++)ptr(r.x)[i]=bf(((i*37+i/13)%199-99)/64.f);
        r.pos=end-B;
        r.beginGPU();
        for(int i=0;i<4;i++){
            r.layer=&r.layers[i];
            if(r.layer->recurrent){
                memset(r.layer->history.contents,0,r.layer->history.length);
                memset(r.layer->ssm.contents,0,r.layer->ssm.length);
            }
            lab_qwen_block(&builder,nullptr,r.layer->recurrent,0);
        }
        [r.enc endEncoding];[r.cmd commit];[r.cmd waitUntilCompleted];
        if(r.cmd.error)throw std::runtime_error(r.cmd.error.localizedDescription.UTF8String);
        r.stages.report(r.pos,B);
    }
}}catch(const std::exception &e){std::cerr<<e.what()<<std::endl;return 1;}
