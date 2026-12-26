        Run r;
        Affine model{tape,4};
        auto path="layers.3.self_attn.";
        r.layers[3].a=model.vector(string(path)+"q_norm.weight",256,true);
        r.layers[3].b=model.vector(string(path)+"k_norm.weight",256,true);
        for(NSString *op in @[@"prepare",@"attention"])
            r.pipes[op.UTF8String]=pipeline(@".cache/uzu/air/packed.metallib",op);
        for(NSString *op in @[@"appendKV",@"splitKV",@"causal",@"gateAttention"])
            r.pipes[op.UTF8String]=pipeline(@".cache/affine-long/long.metallib",op);
        for(auto op:{"scores","values"})
            r.pipes[op]=pipeline([NSString stringWithFormat:@".cache/affine-long/%s.metallib",op]);
        for(auto op:{"nativeStrip","finish"})
            r.pipes[op]=pipeline([NSString stringWithFormat:@".cache/affine-flash/%s.metallib",op]);
        if(r.compact)r.pipes["finishGate"]=pipeline(@".cache/affine-flash/finishGate.metallib");
