// Keep the shared embedding shard and Ora's non-expert tensors. Replace only the routed matrices.
#include "../file.h"
#include <cstring>
#include <map>
#include <filesystem>

int main(int argc,char **argv) try {
    if(argc!=6) throw runtime_error("Usage: export ORA UNSLOTH PLAN SCALES NEW_FIRST_SHARD");
    if(filesystem::exists(argv[5])) throw runtime_error("Output already exists");
    File ora(argv[1]),unsloth(argv[2]);
    const auto cap=ora.require_shard(0,2);
    unsloth.require_shard(0,2);
    ifstream plan(argv[3]);
    map<string,pair<string,int>> selected;
    string name,type;
    int source;
    while(plan>>name>>type>>source) {
        if(source<0 || source>1 || name.find("_exps.weight")==string::npos ||
           name.rfind("blk.40.",0)==0 || !selected.emplace(name,make_pair(type,source)).second)
            throw runtime_error("Bad selection");
    }
    if(selected.size()!=120) throw runtime_error("Incomplete plan");
    auto doc=gguf_init_empty();
    gguf_set_kv(doc,ora.doc);
    gguf_set_val_str(doc,"general.name","Blazer Qwen4 35B A3B");
    int count=0;
    uint64_t params=0, payload=0, routed=0, changes=0;
    for(int i=0;i<gguf_get_n_tensors(ora.doc);++i) {
        name=gguf_get_tensor_name(ora.doc,i);
        const auto it=selected.find(name);
        auto *a=ggml_get_tensor(ora.meta,name.c_str());
        auto *t=it!=selected.end() && it->second.second ? ggml_get_tensor(unsloth.meta,name.c_str()) : a;
        if(!t || !ggml_are_same_shape(a,t)) throw runtime_error("Incompatible tensors");
        if(it!=selected.end()) {
            if(it->second.first!=ggml_type_name(t->type) || ggml_blck_size(t->type)!=256 ||
               ggml_nelements(t)!=268435456) throw runtime_error("Invalid matrix "+name);
            routed+=ggml_nbytes(t);
            ++count;
        }
        params+=ggml_nelements(t);
        payload+=ggml_nbytes(t);
        gguf_add_tensor(doc,t);
    }
    if(count!=120) throw runtime_error("Missing experts");
    vector<char> header(gguf_get_meta_size(doc));
    gguf_get_meta_data(doc,header.data());
    ofstream out(argv[5],ios::binary);
    out.exceptions(ios::badbit | ios::failbit);
    out.write(header.data(),header.size());
    for(int i=0;i<gguf_get_n_tensors(doc);++i) {
        name=gguf_get_tensor_name(doc,i);
        auto it=selected.find(name);
        const auto offset=header.size()+gguf_get_tensor_offset(doc,i);
        out.seekp(offset);
        vector<uint8_t> data(gguf_get_tensor_size(doc,i));
        auto &src=it!=selected.end() && it->second.second ? unsloth : ora;
        src.read(name,0,data.data(),data.size());
        if(it!=selected.end()) {
            int stride=ggml_type_size(gguf_get_tensor_type(doc,i));
            vector<ggml_fp16_t> scales(data.size()/stride);
            ifstream in(string(argv[4])+"/"+name+"."+to_string(it->second.second),ios::binary);
            if(!in.read(reinterpret_cast<char *>(scales.data()),scales.size()*2) || in.peek()!=EOF)
                throw runtime_error("Bad scale count "+name);
            for(size_t j=0;j<scales.size();++j) {
                if(!isfinite(ggml_fp16_to_fp32(scales[j]))) throw runtime_error("Bad scale");
                changes+=memcmp(data.data()+j*stride,&scales[j],2)!=0;
                memcpy(data.data()+j*stride,&scales[j],2);
            }
        }
        out.write(reinterpret_cast<char *>(data.data()),data.size());
    }
    out.close();
    gguf_free(doc);
    const auto size=filesystem::file_size(argv[5]);
    if(size>cap || !changes) throw runtime_error("Budget or scale check failed");
    cout<<"first_bytes "<<size<<" parameters "<<params<<" payload "<<payload<<" bpw "<<8.*payload/params
        <<" routed_bytes "<<routed<<" changed_scales "<<changes<<'\n';
} catch(const exception &e) {cerr<<e.what()<<'\n';return 1;}
