#pragma once
// Identical stock graph for the Mojo and handwritten Metal experiments.
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

static std::vector<char> read_file(std::string path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) throw std::runtime_error("cannot open " + path);
    std::vector<char> data(file.tellg());
    file.seekg(0);
    if (!file.read(data.data(), data.size())) throw std::runtime_error("short read");
    return data;
}

struct StockFFN {
    ggml_backend_t gpu;
    ggml_context *ctx;
    ggml_tensor *y;
    ggml_cgraph *graph;
    ggml_backend_buffer_t buf;

    StockFFN(const std::vector<char> &in, const std::vector<char> &gate,
             const std::vector<char> &up, size_t rows, size_t tokens = 1) {
        if (tokens != 1 && tokens != 2 && tokens != 4) throw std::runtime_error("expected one, two or four tokens");
        const auto width = in.size() / (tokens * sizeof(float));
        if (!width || width % 256 || in.size() % (tokens * sizeof(float)) || !rows ||
            gate.size() != 144ull * (width / 256) * rows || up.size() != gate.size())
            throw std::runtime_error("unsupported Q4_K shape");
        ggml_backend_load_all();
        gpu = ggml_backend_init_by_name("MTL0", nullptr);
        ctx = ggml_init({2u << 20, nullptr, true});
        if (!gpu || !ctx) throw std::runtime_error("ggml Metal init failed");
        auto x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, tokens);
        auto g = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, width, rows);
        auto u = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, width, rows);
        y = ggml_swiglu_split(ctx, ggml_mul_mat(ctx, g, x), ggml_mul_mat(ctx, u, x));
        graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, y);
        buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);
        if (!buf) throw std::runtime_error("ggml buffer allocation failed");
        ggml_backend_tensor_set(x, in.data(), 0, in.size());
        ggml_backend_tensor_set(g, gate.data(), 0, gate.size());
        ggml_backend_tensor_set(u, up.data(), 0, up.size());
    }

    bool compute() {
        if (ggml_backend_graph_compute(gpu, graph) != GGML_STATUS_SUCCESS) return false;
        ggml_backend_synchronize(gpu);
        return true;
    }

    ~StockFFN() {
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        ggml_backend_free(gpu);
    }
};
