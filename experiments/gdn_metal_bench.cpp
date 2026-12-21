// One uncached, unfused recurrent operator with the 4B GGUF's head dimensions.
// Time a synchronized Metal submission. Validate the entire output and final state.
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "json.hpp"
#include <CommonCrypto/CommonDigest.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

int main(int argc, char **argv) try {
    if (argc != 2 && argc != 4)
        throw std::runtime_error("usage: gdn-metal-bench TOKENS [write|compare REFERENCE]");
    const int n = std::stoi(argv[1]);
    if (n < 1 || n > 512)
        throw std::runtime_error("tokens must be 1..512");
    ggml_backend_load_all();
    auto gpu = ggml_backend_init_by_name("MTL0", nullptr);
    if (!gpu)
        throw std::runtime_error("Metal unavailable");
    auto ctx = ggml_init({2u << 20, nullptr, true});
    if (!ctx)
        throw std::runtime_error("context allocation failed");
    auto tensor = [&](int a, int b, int c, int d) {
        return ggml_new_tensor_4d(ctx, GGML_TYPE_F32, a, b, c, d);
    };
    const int width = 128, key_heads = 16, value_heads = 32;
    auto q = tensor(width, key_heads, n, 1), k = tensor(width, key_heads, n, 1);
    auto v = tensor(width, value_heads, n, 1), g = tensor(1, value_heads, n, 1);
    auto b = tensor(1, value_heads, n, 1), s = tensor(width, width, value_heads, 1);
    auto out =
        ggml_gated_delta_net_ext(ctx, q, k, v, g, b, s, nullptr, nullptr, nullptr, nullptr, false);
    auto graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    auto buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);
    if (!buf)
        throw std::runtime_error("GPU buffer allocation failed");
    uint32_t rng = 9;
    for (auto t : {q, k, v, g, b, s}) {
        std::vector<float> data(ggml_nelements(t));
        for (auto &x : data) {
            rng = 1664525u * rng + 1013904223u;
            float u = (rng >> 8) / 16777216.0f;
            x = t == b ? u : (t == g ? -0.1f * u : (u - 0.5f) * 0.2f);
        }
        ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
    }
    std::vector<double> samples;
    for (int rep = 0; rep < 10; ++rep) {
        auto start = std::chrono::steady_clock::now();
        if (ggml_backend_graph_compute(gpu, graph) != GGML_STATUS_SUCCESS)
            throw std::runtime_error("graph failed");
        ggml_backend_synchronize(gpu);
        const double ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        if (rep >= 2)
            samples.push_back(ms);
    }
    std::vector<float> values(ggml_nelements(out));
    ggml_backend_tensor_get(out, values.data(), 0, ggml_nbytes(out));
    if (!std::all_of(values.begin(), values.end(), [](float x) { return std::isfinite(x); }))
        throw std::runtime_error("nonfinite result");
    unsigned char hash[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(values.data(), static_cast<CC_LONG>(ggml_nbytes(out)), hash);
    std::string hex;
    for (auto byte : hash) {
        constexpr char digits[] = "0123456789abcdef";
        hex += digits[byte >> 4];
        hex += digits[byte & 15];
    }
    nlohmann::json row = {{"input", n}, {"ms", samples}, {"output_sha256", hex}};
    if (argc == 4) {
        std::string mode = argv[2];
        if (mode == "write") {
            std::ofstream reference(argv[3], std::ios::binary);
            reference.exceptions(std::ios::failbit | std::ios::badbit);
            reference.write(reinterpret_cast<const char *>(values.data()), ggml_nbytes(out));
        } else if (mode == "compare") {
            std::vector<float> reference(values.size());
            std::ifstream file(argv[3], std::ios::binary);
            file.exceptions(std::ios::failbit | std::ios::badbit);
            file.read(reinterpret_cast<char *>(reference.data()), ggml_nbytes(out));
            double maximum = 0, sse = 0, ref_norm2 = 0;
            size_t different = 0;
            for (size_t i = 0; i < values.size(); ++i) {
                const double diff = double(values[i]) - reference[i];
                maximum = std::max(maximum, std::abs(diff));
                sse += diff * diff;
                ref_norm2 += double(reference[i]) * reference[i];
                different += values[i] != reference[i];
            }
            row["max_abs"] = maximum;
            row["relative_l2"] = std::sqrt(sse / ref_norm2);
            row["different"] = different;
            row["floats"] = values.size();
        } else {
            throw std::runtime_error("unknown comparison mode");
        }
    }
    std::cout << row.dump() << "\n";
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(gpu);
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
}
