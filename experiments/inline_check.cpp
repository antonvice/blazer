// Exercise the actual ggml graph on a captured gate/up pair, plus ineligible shapes.
#include "ffn_stock.h"
#include <algorithm>
#include <cmath>
#include <cstdio>

int main(int argc, char **argv) try {
    if (argc != 2) return 2;
    std::string dir = std::string(argv[1]) + "/";
    auto gate = read_file(dir+"gate.q4k"), up = read_file(dir+"up.q4k");
    auto input = read_file(dir+"input.f32"), reference = read_file(dir+"swiglu.f32");
    if (reference.size() != 2*9216*sizeof(float) || input.size() != 2*2560*sizeof(float)) return 2;
    std::vector<float> gold(2*9216);
    memcpy(gold.data(),reference.data(),reference.size());
    for (int test : {0,1,2}) {
        int n = test == 0 ? 1 : 2;
        auto x = input;
        x.resize(n*2560*sizeof(float));
        StockFFN f(x,gate,up,9216,n);
        if (test == 1) ggml_set_output(f.y->src[0]); // cannot elide a required result
        fprintf(stderr,"LAB_CASE %d\n",test);
        if (!f.compute()) return 3;
        std::vector<float> y(n*9216);
        ggml_backend_tensor_get(f.y,y.data(),0,y.size()*sizeof(float));
        double peak=0, err=0, norm=0;
        for (size_t i=0; i<y.size(); ++i) {
            const double diff=double(y[i])-gold[i];
            peak=std::max(peak,std::abs(diff));
            err+=diff*diff;
            norm+=double(gold[i])*gold[i];
        }
        printf("%d %zu %.9g %.9g\n", test,y.size(),peak,std::sqrt(err/norm));
        if (!(norm>0 && peak<1e-5 && err<1e-8*norm)) return 4;
    }
} catch (const std::exception &e) {
    fprintf(stderr,"%s\n",e.what());
    return 1;
}
