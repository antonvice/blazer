// Verify that both Metal argmax implementations match greedy host sampling.
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>
int main() {
    ggml_backend_load_all();
    auto gpu = ggml_backend_init_by_name("MTL0", nullptr);
    if (!gpu) return 1;
    for (int n : {7, 257, 248320}) {
        auto ctx = ggml_init({1u << 20, nullptr, true});
        auto x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, 5);
        auto y = ggml_argmax(ctx, x);
        auto graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, y);
        auto buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);
        if (!buf) return 2;
        std::vector<float> data(n * 5, -INFINITY);
        data[1] = data[n - 1] = 5;
        data[n + n / 2] = data[2 * n - 1] = -1;
        std::fill(data.begin() + 2*n, data.begin() + 3*n, 0);
        data[5*n - 1] = 1;
        ggml_backend_tensor_set(x, data.data(), 0, data.size()*sizeof(float));
        if (ggml_backend_graph_compute(gpu, graph) != GGML_STATUS_SUCCESS) return 3;
        int32_t ids[5];
        ggml_backend_tensor_get(y, ids, 0, sizeof(ids));
        for (int i=0; i<5; ++i) {
            auto start = data.begin() + i*n;
            int expected = std::max_element(start, start+n) - start;
            printf("%d %d %d %d\n", n, i, expected, ids[i]);
            if (expected != ids[i]) return 4;
        }
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
    ggml_backend_free(gpu);
}
