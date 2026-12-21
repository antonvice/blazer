// Diagnostic runner. Reference and candidate consume the identical prompt and
// optionally the reference continuation, even after a different greedy choice.
#include "llama.h"
#include "ggml-backend.h"
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace fs = std::filesystem;
void save_state(llama_context *ctx, const fs::path &file) {
    const auto flags = LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY;
    std::vector<uint8_t> data(llama_state_seq_get_size_ext(ctx, 0, flags));
    if (llama_state_seq_get_data_ext(ctx, data.data(), data.size(), 0, flags) != data.size())
        throw std::runtime_error("short state read");
    std::ofstream stream(file, std::ios::binary);
    stream.exceptions(std::ios::badbit | std::ios::failbit);
    stream.write(reinterpret_cast<const char *>(data.data()), data.size());
}
int main(int argc, char **argv) try {
    if (argc < 6 || argc > 7) throw std::runtime_error("probe MODEL cpu|gpu PROMPT STEPS OUTDIR [teacher-token-file]");
    const std::string device = argv[2], prompt = argv[3];
    const int steps = std::stoi(argv[4]);
    const fs::path out = argv[5];
    if ((device != "cpu" && device != "gpu") || steps < 1 || steps > 512) throw std::runtime_error("invalid probe arguments");
    fs::create_directories(out);
    ggml_backend_load_all();
    llama_backend_init();
    ggml_backend_dev_t devices[] = {nullptr, nullptr};
    auto mp = llama_model_default_params();
    if (device == "gpu") {
        devices[0] = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
        if (!devices[0]) throw std::runtime_error("requested GPU unavailable");
    }
    mp.devices = devices;
    mp.n_gpu_layers = devices[0] ? 999 : 0;
    auto model = llama_model_load_from_file(argv[1], mp);
    if (!model) throw std::runtime_error("model load failed");
    auto cp = llama_context_default_params();
    cp.n_ctx = 1024; cp.n_batch = 512; cp.n_ubatch = 512;
    cp.n_threads = cp.n_threads_batch = 4;
    cp.offload_kqv = cp.op_offload = devices[0] != nullptr;
    auto ctx = llama_init_from_model(model, cp);
    if (!ctx) throw std::runtime_error("context creation failed");
    auto vocab = llama_model_get_vocab(model);
    const auto nv = llama_vocab_n_tokens(vocab);
    std::vector<llama_token> tokens(prompt.size() + 16);
    auto n = llama_tokenize(vocab, prompt.data(), prompt.size(), tokens.data(), tokens.size(), true, true);
    if (n <= 0 || n > 512 || n+steps > 1024) throw std::runtime_error("invalid prompt size");
    if (llama_decode(ctx, llama_batch_get_one(tokens.data(), n))) throw std::runtime_error("prefill failed");
    std::ifstream teacher;
    if (argc == 7) {
        teacher.open(argv[6]);
        if (!teacher) throw std::runtime_error("missing teacher tokens");
    }
    std::ofstream ids(out/"tokens.txt"), logits(out/"logits.f32", std::ios::binary), output(out/"text.txt");
    for (auto *file : {&ids, &logits, &output}) file->exceptions(std::ios::failbit | std::ios::badbit);
    for (int i = 0; i < steps; i++) {
        float *row = llama_get_logits_ith(ctx, -1);
        if (!row || !std::all_of(row, row+nv, [](float x){return std::isfinite(x);})) throw std::runtime_error("invalid logits");
        llama_token id = std::max_element(row, row+nv)-row;
        ids << id << '\n';
        logits.write(reinterpret_cast<const char *>(row), nv*sizeof(float));
        int len = llama_token_to_piece(vocab, id, nullptr, 0, 0, true);
        if (len < 0) {
            std::string piece(-len, '\0');
            if (llama_token_to_piece(vocab,id,piece.data(),piece.size(),0,true) != -len) throw std::runtime_error("detokenize failed");
            output << piece;
        }
        if (i == 0 || i == 31 || i+1 == steps) save_state(ctx, out/("state-"+std::to_string(i)+".bin"));
        if (i+1 == steps) break;
        if (teacher.is_open() && (!(teacher >> id) || id < 0 || id >= nv)) throw std::runtime_error("invalid teacher token");
        if (llama_decode(ctx, llama_batch_get_one(&id,1))) throw std::runtime_error("decode failed");
    }
    std::cout << "prompt=" << n << " steps=" << steps << " vocab=" << nv << "\n";
    llama_free(ctx); llama_model_free(model); llama_backend_free();
    return 0;
} catch (const std::exception &e) { std::cerr << e.what() << '\n'; return 1; }
