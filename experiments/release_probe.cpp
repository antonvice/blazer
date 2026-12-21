// Fresh-process, batch-one inference at an exact prompt length. Output digests
// cover the entire vocabulary and recurrent state at two late positions.
#include "llama.h"
#include "ggml-backend.h"
#include "json.hpp"
#include <CommonCrypto/CommonDigest.h>
#include <libproc.h>
#include <sys/resource.h>
#include <unistd.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <vector>

using clock_type = std::chrono::steady_clock;
using json = nlohmann::json;
double elapsed(clock_type::time_point start) {
    return std::chrono::duration<double>(clock_type::now() - start).count();
}
std::string sha(const void *ptr, size_t bytes) {
    unsigned char out[CC_SHA256_DIGEST_LENGTH];
    if (bytes > UINT32_MAX)
        throw std::runtime_error("digest input too large");
    CC_SHA256(ptr, static_cast<CC_LONG>(bytes), out);
    const char hex[] = "0123456789abcdef";
    std::string result;
    for (auto b : out) {
        result += hex[b >> 4];
        result += hex[b & 15];
    }
    return result;
}
std::vector<llama_token> tokenize(const llama_vocab *vocab, const std::string &text) {
    std::vector<llama_token> out(text.size() + 16);
    int n = llama_tokenize(vocab, text.data(), text.size(), out.data(), out.size(), false, false);
    if (n <= 0)
        throw std::runtime_error("tokenization failed");
    out.resize(n);
    return out;
}
json snapshot(llama_context *ctx, float *logits, int nv) {
    if (!std::all_of(logits, logits + nv, [](float x) { return std::isfinite(x); }))
        throw std::runtime_error("nonfinite logits");
    auto flags = LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY;
    std::vector<uint8_t> state(llama_state_seq_get_size_ext(ctx, 0, flags));
    if (state.size() < 1024 ||
        llama_state_seq_get_data_ext(ctx, state.data(), state.size(), 0, flags) != state.size())
        throw std::runtime_error("incomplete recurrent state");
    return {{"state_bytes", state.size()},
            {"state_sha256", sha(state.data(), state.size())},
            {"logits_sha256", sha(logits, nv * sizeof(float))}};
}
int main(int argc, char **argv) try {
    if (argc != 7)
        throw std::runtime_error("release_probe MODEL cpu|MTL0 CTX N_OUT CORPUS OUTPUT");
    std::string device = argv[2];
    int limit = std::stoi(argv[3]), count = std::stoi(argv[4]), n = limit - count;
    if ((device != "cpu" && device != "MTL0") || count < 2 || n < 32)
        throw std::runtime_error("bad workload");
    ggml_backend_load_all();
    llama_backend_init();
    ggml_backend_dev_t devices[] = {nullptr, nullptr};
    if (device != "cpu" && !(devices[0] = ggml_backend_dev_by_name(device.c_str())))
        throw std::runtime_error("Metal unavailable");
    auto mp = llama_model_default_params();
    mp.devices = devices;
    mp.n_gpu_layers = devices[0] ? 999 : 0;
    auto model = llama_model_load_from_file(argv[1], mp);
    if (!model || limit > llama_model_n_ctx_train(model))
        throw std::runtime_error("model or context invalid");
    auto cp = llama_context_default_params();
    cp.n_ctx = limit;
    cp.n_batch = cp.n_ubatch = 512;
    cp.n_threads = cp.n_threads_batch = 4;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.offload_kqv = cp.op_offload = devices[0] != nullptr;
    auto ctx = llama_init_from_model(model, cp);
    if (!ctx)
        throw std::runtime_error("context allocation failed");
    const auto vocab = llama_model_get_vocab(model);
    int nv = llama_vocab_n_tokens(vocab);
    std::ifstream in(argv[5], std::ios::binary);
    if (!in)
        throw std::runtime_error("missing corpus");
    // Read enough distinct prose/code bytes for the actual requested prefix.
    std::string excerpt(size_t(n) * 8, '\0');
    in.read(excerpt.data(), excerpt.size());
    excerpt.resize(in.gcount());
    auto body = tokenize(vocab, excerpt);
    auto tokens = tokenize(vocab, "Project archive. The tracking code is CEDAR-417.\n");
    auto suffix =
        tokenize(vocab, "\nQuestion: What was the tracking code given at the beginning?\nAnswer:");
    auto needed = n - tokens.size() - suffix.size();
    if (needed > body.size())
        throw std::runtime_error("insufficient real input");
    tokens.insert(tokens.end(), body.begin(), body.begin() + needed);
    tokens.insert(tokens.end(), suffix.begin(), suffix.end());
    json row = {{"context", limit},
                {"input", n},
                {"output", count},
                {"input_sha256", sha(tokens.data(), n * sizeof(llama_token))}};
    auto start = clock_type::now();
    for (int pos = 0; pos < n; pos += 512) {
        int chunk = std::min(512, n - pos);
        auto batch = llama_batch_get_one(tokens.data() + pos, chunk);
        std::vector<int8_t> flags(chunk, 0);
        if (pos + chunk == n)
            flags.back() = 1;
        batch.logits = flags.data();
        if (llama_decode(ctx, batch))
            throw std::runtime_error("prefill failed");
    }
    auto logits = llama_get_logits_ith(ctx, -1);
    if (!logits)
        throw std::runtime_error("no logits");
    auto id = llama_token(std::max_element(logits, logits + nv) - logits);
    row["ttft_s"] = elapsed(start);
    row["prompt_snapshot"] = snapshot(ctx, logits, nv);
    std::vector<llama_token> generated = {id};
    start = clock_type::now();
    for (int i = 1; i < count; ++i) {
        if (llama_decode(ctx, llama_batch_get_one(&id, 1)))
            throw std::runtime_error("decode failed");
        logits = llama_get_logits_ith(ctx, -1);
        if (!logits)
            throw std::runtime_error("no decode logits");
        id = std::max_element(logits, logits + nv) - logits;
        generated.push_back(id);
    }
    row["decode_tps"] = (count - 1) / elapsed(start);
    row["final_snapshot"] = snapshot(ctx, logits, nv);
    row["ids"] = generated;
    rusage_info_v4 mem{};
    if (proc_pid_rusage(getpid(), RUSAGE_INFO_V4, reinterpret_cast<rusage_info_t *>(&mem)))
        throw std::runtime_error("memory counters unavailable");
    row["peak_physical_bytes"] = mem.ri_lifetime_max_phys_footprint;
    row["resident_bytes"] = mem.ri_resident_size;
    std::ofstream out(argv[6]);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out << row.dump() << '\n';
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
