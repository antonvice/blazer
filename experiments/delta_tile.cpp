// Compare the general Mojo row kernel with the 128-wide, multi-token specialization.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
#include "../engine/dispatch.h"

int main() {
    constexpr intptr_t w = 128, sk = 8*w, sq = 16*w, sv = 16*w, so = 16*w;
    constexpr int length = 128;
    std::mt19937 gen(47);
    std::uniform_real_distribution<float> random(-0.25f, 0.25f);
    auto values = [&](size_t n) {
        std::vector<float> x(n);
        for (auto & v : x) v = random(gen);
        return x;
    };
    auto initial = values(w*w), key = values(length*sk), query = values(length*sq);
    auto val = values(length*sv), decays = values(length), betas = values(length);
    for (auto & v : decays) v = std::exp(-std::abs(v));
    auto a = initial, b = initial;
    std::vector<float> ao(length*so), bo(length*so);
    const float scale = 1.0f / std::sqrt(float(w));
    std::puts("tokens,tile,round,mode,ns");
    for (int n : {1, 2, 8, 31, 128}) {
        for (int tile : {4, 8, 16, 32}) {
            auto run = [&](bool tiled) {
                auto & s = tiled ? b : a;
                auto & out = tiled ? bo : ao;
                for (int t = 0; t < n;) {
                    const float * prev = t ? s.data() : initial.data();
                    if (tiled) {
                        const int count = std::min(tile, n-t);
                        lab_delta_tile_128(prev,s.data(),key.data()+t*sk,query.data()+t*sq,val.data()+t*sv,
                                           out.data()+t*so,decays.data()+t,betas.data()+t,scale,count,sk,sq,sv,so);
                        t += count;
                    } else {
                        lab_delta_head(prev,s.data(),key.data()+t*sk,query.data()+t*sq,val.data()+t*sv,
                                       out.data()+t*so,decays[t],betas[t],scale,w);
                        ++t;
                    }
                }
            };
            run(false);
            run(true);
            if (std::memcmp(a.data(),b.data(),a.size()*sizeof(float)) ||
                std::memcmp(ao.data(),bo.data(),ao.size()*sizeof(float))) {
                std::fprintf(stderr,"mismatch: tokens=%d tile=%d\n",n,tile);
                return 1;
            }
            for (int r = 0; r < 9; ++r) for (int order = 0; order < 2; ++order) {
                const bool tiled = (r+order)%2;
                const int reps = std::max(4, 128/n);
                const auto start = std::chrono::steady_clock::now();
                for (int rep = 0; rep < reps; ++rep) run(tiled);
                const auto ns = std::chrono::duration<double,std::nano>(std::chrono::steady_clock::now()-start).count()/reps;
                std::printf("%d,%d,%d,%s,%.3f\n", n,tile,r,tiled?"tile":"row",ns);
            }
        }
    }
}
