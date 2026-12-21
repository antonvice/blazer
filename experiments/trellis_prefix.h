// Store prompt state only. Decode uses different recurrence math, so reprocess
// assistant tokens as part of the next prompt. Callers own the full transcript.
struct Prefix {
    std::vector<int> ids;
    std::vector<uint8_t> bytes;
    int mode=0,next=-1;
    static int signature(const Run &r){
        int bits=(r.promptSize==1)*2+(r.promptSize>32);
        for(int n:{K,10240,12352,18432})bits=bits*2+r.reduceScales(n);
        return bits;
    }
    template<class F> static void buffers(Run &r,F visit){
        for(auto &l:r.layers){
            visit(l.history,l.recurrent?l.history.length:r.pos*8*headBytes());
            if(l.recurrent)visit(l.ssm,l.ssm.length);
        }
        visit(r.logits,r.logits.length);
    }
    bool matches(const Run &r,const int *input)const{
        return !ids.empty()&&ids.size()<=r.promptSize&&std::equal(ids.begin(),ids.end(),input);
    }
    int restore(Run &r,const int *input){
        if(mode!=signature(r)||!matches(r,input))return -1;
        r.pos=ids.size();
        auto p=bytes.data();
        buffers(r,[&](Buffer b,size_t size){memcpy(b.contents,p,size);p+=size;});
        return next;
    }
    void save(Run &r,const int *input,int token){
        ids.clear();
        size_t size=0;
        buffers(r,[&](Buffer,size_t n){size+=n;});
        bytes.resize(size);
        auto p=bytes.data();
        buffers(r,[&](Buffer b,size_t n){memcpy(p,b.contents,n);p+=n;});
        next=token;
        mode=signature(r);
        ids.assign(input,input+r.pos);
    }
};
struct Sessions {
    struct Entry {string key; Prefix latest,alternate;};
    Entry slots[2];
    int recent=0;
    Prefix &get(const string &key,const Run &r,const int *input){
        if(key.size()>128)throw std::runtime_error("session key too long");
        if(slots[recent].key!=key)recent=1-recent;
        auto &e=slots[recent];
        if(e.key!=key)e={key,{},{}};
        // For this checkpoint the projection scale order alternates at 32-token
        // boundaries from 65 through 256. Preserve the last state of each order.
        if(!e.latest.matches(r,input))e.alternate={};
        else if(e.latest.ids.size()>64&&e.latest.mode!=Prefix::signature(r))
            std::swap(e.latest,e.alternate);
        if(r.promptSize>256)e.alternate={};
        return e.latest;
    }
};
