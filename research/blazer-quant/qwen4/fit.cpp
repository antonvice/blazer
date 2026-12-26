// Refit only the leading FP16 scale of IQ2/3 blocks. The codewords stay fixed.
#include "../file.h"
#include <cstring>
#include <thread>

extern "C" void blazer_block_stats(const float *, const float *, const float *, float *, int64_t, int64_t);

struct Block {
    float energy, dot, norm;
    double factor() const { return norm > 0 ? max(0.f,dot/norm) : 1; }
    double loss(double r) const { return energy + r*(r*norm-2*dot); }
};
static_assert(sizeof(Block)==3*sizeof(float));

// Normalize fitted scales to keep the expert's original quantized output energy.
static double fit(const Block *stats, const uint8_t *packed, int stride, int blocks,
                  ggml_fp16_t *scales, double &before) {
    double energy=0, norm=0, fitted=0, old=0, loss=0;
    for (int b=0;b<blocks;++b) {
        auto s=stats[b];
        energy+=s.energy;
        norm+=s.norm;
        fitted+=s.norm*s.factor()*s.factor();
        old+=s.loss(1);
    }
    if (!(energy>0 && fitted>0 && isfinite(energy) && isfinite(fitted))) return -1;
    const double gain=sqrt(norm/fitted);
    for (int b=0;b<blocks;++b) {
        ggml_fp16_t d;
        memcpy(&d,packed+b*stride,2);
        const float base=ggml_fp16_to_fp32(d);
        scales[b]=ggml_fp32_to_fp16(base*gain*stats[b].factor());
        loss+=stats[b].loss(base ? ggml_fp16_to_fp32(scales[b])/base : 1);
    }
    before=old/energy;
    if (!isfinite(loss)) return -1;
    if (loss>old) {
        for(int b=0;b<blocks;++b) memcpy(scales+b,packed+b*stride,2);
        loss=old;
    }
    return max(0.,loss/energy);
}

static void evaluate(File &ref, File &cal, File &candidate, const string &name, int id, const string &dir) {
    auto *t=ggml_get_tensor(ref.meta,name.c_str());
    auto *q=ggml_get_tensor(candidate.meta,name.c_str());
    if (!q || t->type!=GGML_TYPE_BF16 || !ggml_are_same_shape(t,q) || t->ne[0]%256 ||
        t->ne[2]!=256 || t->ne[3]!=1 || ggml_nelements(t)!=268435456)
        throw runtime_error("Unexpected expert layout "+name);
    const auto type=q->type;
    if (type!=GGML_TYPE_IQ2_XXS && type!=GGML_TYPE_IQ2_XS && type!=GGML_TYPE_IQ2_S && type!=GGML_TYPE_IQ3_XXS)
        throw runtime_error("Unsupported scale layout");
    const int cols=t->ne[0], rows=t->ne[1], experts=t->ne[2], n=cols*rows;
    const int blocks=n/256, stride=ggml_type_size(type);
    vector<float> counts(experts), imp(cols*experts);
    cal.floats(name+".counts",experts,0,counts);
    cal.floats(name+".in_sum2",imp.size(),0,imp);
    for(float a:imp) if (!(a>=0 && isfinite(a))) throw runtime_error("Invalid importance");
    vector<ggml_bf16_t> source(n*experts);
    vector<uint8_t> packed(ggml_nbytes(q));
    ref.read(name,0,source.data(),source.size()*2);
    candidate.read(name,0,packed.data(),packed.size());
    vector<ggml_fp16_t> scales(blocks*experts);
    vector<double> error(experts), original(experts);
    vector<thread> pool;
    for(int worker=0;worker<4;++worker) pool.emplace_back([&,worker]{
        vector<float> w(n), decoded(n);
        vector<Block> stats(blocks);
        for(int e=worker;e<experts;e+=4) {
            auto ptr=packed.data()+e*blocks*stride;
            ggml_bf16_to_fp32_row(source.data()+e*n,w.data(),n);
            ggml_get_type_traits(type)->to_float(ptr,decoded.data(),n);
            blazer_block_stats(w.data(),decoded.data(),imp.data()+e*cols,
                               reinterpret_cast<float *>(stats.data()),cols,rows);
            error[e]=fit(stats.data(),ptr,stride,blocks,scales.data()+e*blocks,original[e]);
        }
    });
    for(auto &thread:pool) thread.join();
    double total=0,mean=0,tail=0,old=0;
    for(int e=0;e<experts;++e) {
        if (!(counts[e]>0 && isfinite(counts[e]) && error[e]>=0 && original[e]<1))
            throw runtime_error("Missing calibration or incompatible source "+name+" expert "+to_string(e));
        total+=counts[e];
        old+=counts[e]*original[e];
        mean+=counts[e]*error[e];
        tail=max(tail,error[e]);
    }
    ofstream out(dir+"/"+name+"."+to_string(id),ios::binary);
    out.exceptions(ios::badbit | ios::failbit);
    out.write(reinterpret_cast<const char *>(scales.data()),scales.size()*2);
    out.close();
    cout<<name<<" "<<ggml_type_name(type)<<" "<<packed.size()<<" "<<mean/total<<" "<<tail<<" "<<id<<" "<<old/total<<endl;
}

int main(int argc,char **argv) try {
    if(argc!=7) throw runtime_error("Usage: fit BF16_PART PART_NUMBER IMATRIX ORA UNSLOTH NEW_DIR");
    File ref(argv[1]),cal(argv[3]),ora(argv[4]),unsloth(argv[5]);
    ref.require_shard(stoi(argv[2])-1,3);
    cal.require_shard();
    ora.require_shard(0,2);
    unsloth.require_shard(0,2);
    int count=0;
    for(int i=0;i<gguf_get_n_tensors(ref.doc);++i) {
        string name=gguf_get_tensor_name(ref.doc,i);
        if(name.find("_exps.weight")==string::npos || name.rfind("blk.40.",0)==0) continue;
        evaluate(ref,cal,ora,name,0,argv[6]);
        evaluate(ref,cal,unsloth,name,1,argv[6]);
        ++count;
    }
    if(!count) throw runtime_error("No expert matrices");
    cout<<"# complete "<<count<<endl;
} catch (const exception &e) { cerr<<e.what()<<'\n'; return 1; }
