// Time synchronized one-token GGML projections with model shapes and synthetic data.
// Independent weight buffers amortize the cost of a single graph submission.
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "gguf.h"
#include "json.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <numeric>
#include <vector>
#include <iostream>
#include <map>
#include <random>
#include <set>
#include <stdexcept>

using namespace std;
using json = nlohmann::json;
using Shape = tuple<int,int,int,bool,ggml_type>;

static json bench(ggml_backend_t gpu, Shape shape) {
    auto [cols, rows, experts, down, type] = shape;
    const int used = experts > 1 ? 8 : 1;
    if (experts != 1 && experts != 256) throw runtime_error("Expected dense or Qwen4 top-8/256");
    const size_t bytes = ggml_row_size(type, cols)*rows*experts;
    const int count = experts > 1 ? 1 : clamp(int((64<<20)/(ggml_row_size(GGML_TYPE_Q4_K,cols)*rows)), 3, 32);
    auto ctx = ggml_init({2u<<20,nullptr,true});
    auto graph = ggml_new_graph(ctx);
    auto x = ggml_new_tensor_2d(ctx,GGML_TYPE_F32,cols,down ? used : 1);
    auto ids = experts > 1 ? ggml_new_tensor_1d(ctx,GGML_TYPE_I32,used) : nullptr;
    vector<ggml_tensor *> weights;
    ggml_tensor *out = nullptr;
    for (int i=0; i<count; ++i) {
        auto w = ggml_new_tensor_3d(ctx,type,cols,rows,experts);
        weights.push_back(w);
        out = ids ? ggml_mul_mat_id(ctx,w,x,ids) : ggml_mul_mat(ctx,w,x);
        if (!ggml_backend_supports_op(gpu,out)) throw runtime_error("Device does not support requested projection");
        ggml_build_forward_expand(graph,out);
    }
    auto buf = ggml_backend_alloc_ctx_tensors(ctx,gpu);
    if (!buf) throw runtime_error("Device allocation failed");
    vector<float> input(ggml_nelements(x)), row(cols), im(cols,1);
    mt19937 rng(71);
    auto sample = [&]() { return (int(rng()%101)-50)*0.001f; };
    generate(input.begin(),input.end(),sample);
    generate(row.begin(),row.end(),sample);
    ggml_backend_tensor_set(x,input.data(),0,ggml_nbytes(x));
    vector<uint8_t> data(bytes);
    const auto stride = ggml_quantize_chunk(type,row.data(),data.data(),0,1,cols,im.data());
    if (stride!=ggml_row_size(type,cols)) throw runtime_error("Invalid quantized row");
    for (size_t i=stride; i<bytes; i*=2) memcpy(data.data()+i,data.data(),min(i,bytes-i));
    for (auto w : weights) ggml_backend_tensor_set(w,data.data(),0,bytes);
    vector<double> times;
    for (int rep=0; rep<15; ++rep) {
        if (ids) {
            int32_t selected[8];
            for (int i=0; i<used; ++i) selected[i]=(rep*13+i*31)%experts;
            ggml_backend_tensor_set(ids,selected,0,sizeof(selected));
        }
        ggml_backend_synchronize(gpu);
        auto start = chrono::steady_clock::now();
        if (ggml_backend_graph_compute(gpu,graph)!=GGML_STATUS_SUCCESS) throw runtime_error("Graph failed");
        ggml_backend_synchronize(gpu);
        const double us = chrono::duration<double,micro>(chrono::steady_clock::now()-start).count()/count;
        if (rep>=4) times.push_back(us);
    }
    vector<float> values(ggml_nelements(out));
    ggml_backend_tensor_get(out,values.data(),0,ggml_nbytes(out));
    ggml_get_type_traits(type)->to_float(data.data(),row.data(),cols);
    for (int i=0; i<used; ++i) {
        const float ref = inner_product(row.begin(),row.end(),input.begin()+(down ? i*cols : 0),0.f);
        for (int j=0; j<rows; ++j) {
            float v = values[i*rows+j];
            if (!isfinite(v) || abs(v-ref)>0.001f+abs(ref)*.03f) throw runtime_error("Projection mismatch");
        }
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return {{"columns",cols},{"rows",rows},{"experts",experts},{"down",down},
            {"type",ggml_type_name(type)},{"copies",count},{"us",times}};
}

int main(int argc, char **argv) try {
    if (argc!=4) throw runtime_error("Usage: profile DEVICE MODEL.gguf SCORES.txt");
    auto gpu=ggml_backend_init_by_name(argv[1],nullptr);
    if (!gpu) throw runtime_error("Requested device unavailable");
    auto dev=ggml_backend_get_device(gpu);
    auto kind=ggml_backend_dev_type(dev);
    if (kind!=GGML_BACKEND_DEVICE_TYPE_GPU && kind!=GGML_BACKEND_DEVICE_TYPE_IGPU)
        throw runtime_error("GPU required");
    ggml_context *meta=nullptr;
    auto doc=gguf_init_from_file(argv[2],{true,&meta});
    if (!doc) throw runtime_error("Invalid model");
    map<string,ggml_type> types;
    for (auto t : {GGML_TYPE_Q3_K,GGML_TYPE_Q4_K,GGML_TYPE_Q5_K,GGML_TYPE_Q6_K,GGML_TYPE_IQ2_XXS,
                  GGML_TYPE_IQ2_XS,GGML_TYPE_IQ2_S,GGML_TYPE_IQ3_XXS,GGML_TYPE_IQ3_S})
        types.emplace(ggml_type_name(t),t);
    ifstream scores(argv[3]);
    string name,format;
    map<Shape,set<string>> groups;
    size_t bytes;
    double mean,worst;
    while (scores>>name && name!="#" && scores>>format>>bytes>>mean>>worst) {
        auto t=ggml_get_tensor(meta,name.c_str());
        auto type=types.at(format);
        if (!t || t->ne[3]!=1 || t->ne[0]%256 || ggml_row_size(type,t->ne[0])*t->ne[1]*t->ne[2]!=bytes)
            throw runtime_error("Mismatched tensor "+name);
        groups[{t->ne[0],t->ne[1],t->ne[2],t->ne[2]>1 && name.find("ffn_down")!=string::npos,type}].insert(name);
    }
    if (groups.empty() || name!="#") throw runtime_error("Incomplete scores");
    json result={{"device",argv[1]},{"chip",ggml_backend_dev_description(dev)},{"tokens",1}};
    vector<Shape> order;
    for (auto &g : groups) order.push_back(g.first);
    for (int pass=0; pass<4; ++pass) {
        if (!(pass%2)) shuffle(order.begin(),order.end(),mt19937(17+pass));
        for (auto shape : order) {
            auto row=bench(gpu,shape);
            row["pass"]=pass;
            row["names"]=groups.at(shape);
            result["runs"].push_back(row);
        }
        reverse(order.begin(),order.end());
    }
    cout<<result.dump()<<'\n';
    gguf_free(doc);
    ggml_free(meta);
    ggml_backend_free(gpu);
} catch (const exception &e) { cerr<<e.what()<<'\n'; return 1; }
