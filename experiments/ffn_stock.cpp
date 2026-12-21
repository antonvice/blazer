#include "ffn_stock.h"
#include <cstdio>
#include <memory>

static std::unique_ptr<StockFFN> stock;

extern "C" int stock_eval() {
    return stock && stock->compute();
}

extern "C" int stock_enqueue() {
    return stock && ggml_backend_graph_compute_async(stock->gpu, stock->graph) == GGML_STATUS_SUCCESS;
}

extern "C" void stock_wait() {
    ggml_backend_synchronize(stock->gpu);
}

extern "C" void stock_free() {
    stock.reset();
}

static int init_capture(const char *path, size_t tokens) try {
    std::string dir = std::string(path) + "/";
    auto ref = read_file(dir + "swiglu.f32");
    if (ref.size() % (tokens * sizeof(float))) return 0;
    stock = std::make_unique<StockFFN>(read_file(dir + "input.f32"), read_file(dir + "gate.q4k"),
                                       read_file(dir + "up.q4k"), ref.size() / (tokens * sizeof(float)), tokens);
    if (!stock_eval()) return 0;
    std::vector<char> result(ref.size());
    ggml_backend_tensor_get(stock->y, result.data(), 0, result.size());
    return result == ref;
} catch (const std::exception &e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 0;
}

extern "C" int stock_init(const char *path) { return init_capture(path, 1); }
extern "C" int stock_init_pair(const char *path) { return init_capture(path, 2); }
