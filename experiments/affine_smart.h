// Request-local shortlist and timing window. All positions refer to target IDs.
extern "C" uint8_t lab_script(const uint8_t*,int32_t);
extern "C" int32_t lab_choose_rows(const int32_t*,int32_t,const uint8_t*,int32_t,uint8_t*,int64_t*,int32_t);
extern "C" int32_t lab_mtp_decision(int64_t,int64_t,int64_t,int64_t,int32_t,int32_t,int32_t);

struct Shortlist {
    static constexpr int common=32768,extra=8192;
    Buffer ids=alloc(4*(common+extra+CTX+8));
    std::vector<uint8_t> scripts,seen;
    int size=0;
    int *rows(){return (int*)ids.contents;}
    void prepare(const llama_vocab *v){
        scripts.resize(N);
        for(int t=common;t<N;t++){
            uint8_t buf[512];
            int n=llama_token_to_piece(v,t,(char*)buf,sizeof buf,0,true);
            if(n>0)scripts[t]=lab_script(buf,n);
        }
        for(int i=0;i<common;i++)rows()[i]=i;
    }
    void add(int id){
        if(!seen[id]){seen[id]=1;rows()[size++]=id;}
    }
    void reset(const int *prompt,int n){
        seen.assign(N,0);
        std::fill_n(seen.begin(),common,1);
        size=common;add(248044);add(248046);
        int64_t tail[extra];
        int count=lab_choose_rows(prompt,n,scripts.data(),N,seen.data(),tail,extra);
        for(int i=0;i<count;i++)rows()[size++]=int(tail[i]);
    }
    int padded(){
        int n=(size+7)&~7;
        std::fill(rows()+size,rows()+n,0);
        return n;
    }
};

struct Budget {
    int64_t single[3]={};
    int probes=0,hits=0,passes=0,warning=0,stopped=0;
    double elapsed=0;
    void observe(bool matched,double ms,int emitted){
        hits+=matched;elapsed+=ms;
        if(++passes<8)return;
        warning=lab_mtp_decision(single[0],single[1],single[2],llround(elapsed*1000),passes,hits,warning);
        if(warning==2)stopped=emitted;
        hits=passes=0;elapsed=0;
    }
};
