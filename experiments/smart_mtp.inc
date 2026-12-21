// Single-slot, separate Qwen3.5-4B drafter only. All mutations are to the
// private compact copy. The target and the mapped GGUF remain read-only.
#include "src/llama-model.h"
#include "ggml-backend.h"

extern "C" uint8_t lab_script(const uint8_t *, int32_t);
extern "C" int32_t lab_choose_rows(const int32_t *, int32_t, const uint8_t *, int32_t,
                                   uint8_t *, int64_t *, int32_t);
extern "C" int32_t lab_shutdown(int64_t, int64_t, int32_t, int32_t);

struct lab_smart_mtp {
    static constexpr int vocab=248320, limit=65536, capacity=16384;
    int first=0;
    std::vector<uint8_t> scripts, base, packed;
    std::vector<int64_t> original, active;
    bool enabled=false, halted=false;
    int probes=0, passes=0, hits=0;
#ifdef LAB_SPREAD
    size_t prompt_size=0;
    bool checked=false;
#endif
    int64_t solo[3]={}, elapsed=0;
    const bool trace=getenv("LAB_SMART_TRACE")!=nullptr;

    void init(llama_context *draft) {
        scripts.clear();
        enabled=halted=false;
        if (!draft || !getenv("LAB_SMART")) return;
        const auto *model=llama_get_model(draft);
        const auto *v=llama_model_get_vocab(model);
        if (llama_vocab_n_tokens(v)!=vocab) throw std::runtime_error("Unexpected MTP vocabulary");
        // Force lazy initialization before the request timer.
        const llama_token zero=0;
        llama_model_draft_head_n_outside(model,&zero,1);
        const auto &h=model->draft_head;
        if (!h.w || !h.src || !h.d2t || h.w->ne[1]!=limit || h.src->ne[1]!=vocab ||
            h.w->type!=GGML_TYPE_Q6_K || h.w->ne[0]!=2560 || h.w->nb[1]!=2100 ||
            h.src->nb[1]!=2100 || h.d2t->type!=GGML_TYPE_I64 ||
            h.d2t->ne[0]!=limit || h.in.size()!=vocab) throw std::runtime_error("Expected compact Q6_K draft weights");
        const std::string name=ggml_backend_buffer_name(h.src->buffer);
        if (name!="MTL0" && name!="MTL0_Mapped") throw std::runtime_error("Unknown Metal buffer "+name);
        std::vector<int64_t> ids(limit);
        ggml_backend_tensor_get(h.d2t,ids.data(),0,ids.size()*sizeof(int64_t));
        int end=limit;
        auto special=[&](int64_t id){
            return id<0 || id>=vocab ||
                (llama_vocab_get_attr(v,id)&(LLAMA_TOKEN_ATTR_CONTROL|LLAMA_TOKEN_ATTR_USER_DEFINED));
        };
        while (end>0 && special(ids[end-1])) --end;
        if (end<capacity) throw std::runtime_error("Insufficient normal rows");
        first=end-capacity;
        original.assign(ids.begin()+first,ids.begin()+end);
        GGML_ASSERT(std::is_sorted(original.begin(),original.end()));
        active=original;
        base=h.in;
        for (auto id:original) {
            if (special(id)) throw std::runtime_error("Special token inside MTP tail");
            base[id]=0;
        }
        scripts.resize(vocab);
        uint8_t piece[1024];
        for (int t=0;t<vocab;t++) {
            const int n=llama_token_to_piece(v,t,(char *)piece,sizeof(piece),0,false);
            if (n>0 && n<=int(sizeof(piece))) scripts[t]=lab_script(piece,n);
        }
        fprintf(stderr,"LAB_SMART ready rows=%d reserve=%d\n",limit,capacity);
    }

    void begin(llama_context *draft, const llama_tokens &prompt, bool eligible) {
        enabled=halted=false;
        probes=passes=hits=0;
        elapsed=0;
        if (scripts.empty()) return;
        enabled=eligible;
#ifdef LAB_SPREAD
        prompt_size=prompt.size();
        checked=false;
#endif
        select(draft,prompt,false);
    }

    void select(llama_context *draft, const llama_tokens &prompt, bool refresh) {
        auto &h=llama_get_model(draft)->draft_head;
        const auto start=ggml_time_us();
        std::vector<int64_t> picked(capacity), next=original;
        auto in=base;
        int added=0;
        if (enabled)
            added=lab_choose_rows(prompt.data(),prompt.size(),scripts.data(),vocab,in.data(),picked.data(),capacity);
        // Retain the original row positions wherever possible. A couple of
        // rare words should not require moving the entire 34 MB tail.
        int cursor=capacity;
        for (int i=0;i<added;i++) {
            const auto id=picked[i];
            if (std::binary_search(original.begin(),original.end(),id)) continue;
            while (cursor && in[original[cursor-1]]) --cursor;
            GGML_ASSERT(cursor>0);
            next[--cursor]=id;
        }
        for (auto id:next) in[id]=1;
        int changed=0;
        if (active!=next) {
            // A completed target leaves no previous draft projection in flight.
            // Sync the separate context before changing the copy and remapping.
            llama_synchronize(draft);
            const size_t stride=h.w->nb[1];
            const int start_row=std::mismatch(active.begin(),active.end(),next.begin()).first-active.begin();
            packed.resize((capacity-start_row)*stride);
            for (int i=start_row;i<capacity;i++) {
                GGML_ASSERT(next[i]>=0 && next[i]<vocab);
                changed+=next[i]!=active[i];
                ggml_backend_tensor_get(h.src,packed.data()+(i-start_row)*stride,next[i]*stride,stride);
            }
            ggml_backend_tensor_set(h.w,packed.data(),(first+start_row)*stride,packed.size());
            ggml_backend_tensor_set(h.d2t,next.data()+start_row,(first+start_row)*sizeof(int64_t),(capacity-start_row)*sizeof(int64_t));
            h.in.swap(in);
            active.swap(next);
        }
        if (trace) {
            GGML_ASSERT(std::count(h.in.begin(),h.in.end(),1)==limit);
            int missing=0;
            for (auto id:prompt) missing+=id<0 || id>=vocab || !h.in[id];
            fprintf(stderr,"LAB_%s [%d,%d,%d,%d,%lld]\n",refresh?"REFRESH":"HEAD",int(enabled),added,changed,missing,
                    (long long)(ggml_time_us()-start));
        }
    }

    // A prompt may request an answer in another script. Check the first four
    // target tokens once, just before the first speculative step.
    void refresh(llama_context *draft, const llama_tokens &prompt, llama_token sampled) {
#ifdef LAB_SPREAD
        if (!enabled || checked || prompt.size()<prompt_size+3) return;
        checked=true;
        llama_tokens seed(prompt.begin()+prompt_size,prompt.begin()+prompt_size+3);
        seed.push_back(prompt.size()==prompt_size+3 ? sampled : prompt[prompt_size+3]);
#else
        if (!enabled || probes!=3 || prompt.size()<3) return;
        probes++;
        const llama_tokens seed={prompt[prompt.size()-3],prompt[prompt.size()-2],prompt.back(),sampled};
#endif
        if (llama_model_draft_head_n_outside(llama_get_model(draft),seed.data(),4)>=3)
            select(draft,seed,true);
    }

    bool solo_step() const {
#ifdef LAB_SPREAD
        return enabled && (halted || (probes<3 && passes==2*(probes+1)));
#else
        return enabled && (halted || (probes<3 && !getenv("LAB_KEEP_MTP")));
#endif
    }

    void observe(int rows,int accepted,int64_t target_us,int64_t total_us) {
        if (!enabled || halted || getenv("LAB_KEEP_MTP")) return;
#ifdef LAB_SPREAD
        if (probes<3 && rows==1) {
#else
        if (probes<3) {
#endif
            if (rows==1 && target_us>0) solo[probes++]=target_us;
            return;
        }
        if (rows!=4 || accepted<0) return;
        elapsed+=total_us;
        hits+=accepted;
        if (++passes<8) return;
        std::sort(solo,solo+3);
        halted=lab_shutdown(solo[1],elapsed,passes,hits);
        if (trace) fprintf(stderr,"LAB_PRICE [%lld,%lld,%d,%d,%d]\n",
                (long long)solo[1],(long long)elapsed,passes,hits,int(halted));
        elapsed=passes=hits=0;
    }
};
