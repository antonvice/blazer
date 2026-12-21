// Same mapped weights, alternating AB/BA in one worker. Deterministic activations.
#define LAB_REPLAY
#include "worker.mm"

static void copied(Run &r,Layer &l){
    int i=&l-r.layers.data();
    auto h=r.mtp->alternateH[i],s=r.mtp->alternateS[i];
    for(int j=0;j<2;j++){
        if(j){
            r.bind("forkstate",{l.history,l.ssm,h,s},true,2,3);r.launch(32*128*128/4);
        }
        r.bind("conv",{r.temp,l.a,j?h:l.history});
        [r.enc setBufferOffset:j*12352*4 atIndex:0];r.arg(3,1);r.launch(8192);
        r.bind("delta",{r.temp,l.b,l.c,l.d,j?s:l.ssm,r.mix});
        [r.enc setBufferOffset:j*12352*4 atIndex:0];[r.enc setBufferOffset:j*4096*4 atIndex:5];
        r.arg(6,1);r.arg(7,0);r.launch(32*512,512);
    }
}

int main()try{
    @autoreleasepool{
        gpu=MTLCreateSystemDefaultDevice();
        if(!gpu)throw std::runtime_error("Metal required");
        setenv("LAB_MLX",".cache/bench001/mlx4",1);
        lean=direct=true;
        Tape tape(".cache/bench001/mlx4/model.safetensors");
        Run r(tape);
        r.pipes["forkstate"]=pipeline(@".cache/affine-mtp/forkstate.metallib");
        r.count=1;
        auto fill=[](Buffer b,int n){
            for(int i=0;i<n;i++)ptr(b)[i]=bf(((i*43+i/11+17)%251-125)/128.f);
        };
        fill(r.norm,K);
        Buffer inputs[32];
        for(int i=0;i<32;i++)if(r.layers[i].recurrent)inputs[i]=alloc(2*12352*4);
        auto &list=r.shortlist;
        list.scripts.resize(N);
        for(int i=0;i<list.common;i++)list.rows()[i]=i;
        int prompt[]={248045,846,198,40001,80001,112345,248046};
        list.reset(prompt,7);
        std::vector<float> reference(N);
        for(string task:{"state","vocab","extended"})for(int pass=-1;pass<20;pass++)@autoreleasepool{
            if(task=="extended"&&pass<0)for(int i=0;i<list.extra-4;i++)list.add(50000+i);
            bool state=task=="state";
            Json row={{"task",task},{"pass",pass},{"count",state?24:list.size}};
            for(int j=0;j<2;j++){
                bool fast=j^(pass>0&&pass%2);
                if(state)for(int i=0;i<32;i++)if(inputs[i]){
                    auto &l=r.layers[i];
                    fill(inputs[i],2*12352);
                    memset(l.history.contents,0,l.history.length);memset(l.ssm.contents,0,l.ssm.length);
                }
                r.beginGPU();
                if(state){
                    for(int i=0;i<32;i++)if(inputs[i]){
                        r.temp=inputs[i];
                        if(fast)r.pairState(r.layers[i]);else copied(r,r.layers[i]);
                    }
                }else if(fast)r.draftVocab();
                else{
                    r.linear(r.head,r.norm,r.logits,true);
                    r.bind("best",{r.logits,r.winner});r.launch(512,512);
                }
                r.finishGPU();
                row[fast?"new_ms":"prior_ms"]=1000*(r.cmd.GPUEndTime-r.cmd.GPUStartTime);
                if(pass<0&&!state){
                    if(!fast)memcpy(reference.data(),r.logits.contents,4*N);
                    else{
                        int best=0;
                        for(int k=0;k<list.size;k++){
                            int t=list.rows()[k];
                            if(reference[t]!=ptr(r.logits)[k])throw std::runtime_error("draft logit mismatch");
                            if(reference[t]>reference[best]||(reference[t]==reference[best]&&t<best))best=t;
                        }
                        if(best!=*(int*)r.winner.contents)throw std::runtime_error("draft argmax mismatch");
                        row["checked"]=list.size;
                    }
                }
            }
            std::cout<<row.dump()<<std::endl;
        }
    }
}catch(const std::exception &e){std::cerr<<e.what()<<std::endl;return 1;}
