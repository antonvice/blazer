// Replay one real request. Synchronizing at group boundaries distorts absolute
// timings, so also run the same tokens with no callback and report both totals.
#include "llama.h"
#include "ggml-backend.h"
#include "json.hpp"
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <map>
#include <string_view>
#include <vector>

using json = nlohmann::json;
using Clock = std::chrono::steady_clock;
using namespace std::literals;

struct Group {
    int calls = 0;
    double ms = 0;
    size_t bytes = 0;
};

struct Profile {
    const char *capture = nullptr;
    int capture_tokens = 1;
    bool head = false;
    int saved = 0;
    std::map<std::string, Group> groups;
    Clock::time_point start;
    size_t weight_bytes = 0;
    bool recurrent = false;

    static bool visit(ggml_tensor *t, bool ask, void *data) {
        auto &p = *static_cast<Profile *>(data);
        const std::string_view name = ggml_get_name(t);
        if (p.capture) {
            const bool up = name == "ffn_up-0";
            const bool gate = name == "ffn_gate-0";
            if (ask) return t->ne[1] == p.capture_tokens && (p.head ? name=="result_output" :
                    (up || gate || name == "ffn_swiglu-0"));
            auto save = [&](ggml_tensor *x, const char *file, ggml_type type) {
                if (!x || x->type != type || !ggml_is_contiguous(x))
                    throw std::runtime_error(std::string("unexpected tensor: ") + file);
                std::vector<char> bytes(ggml_nbytes(x));
                ggml_backend_tensor_get(x, bytes.data(), 0, bytes.size());
                std::ofstream out(std::string(p.capture) + "/" + file, std::ios::binary);
                out.exceptions(std::ios::failbit | std::ios::badbit);
                out.write(bytes.data(), bytes.size());
                ++p.saved;
            };
            if (p.head) {
                if (t->op != GGML_OP_MUL_MAT || t->ne[0] != 248320 || t->src[0]->type != GGML_TYPE_Q6_K)
                    throw std::runtime_error("unexpected vocabulary projection");
                save(t->src[1], "input.f32", GGML_TYPE_F32);
                save(t, "logits.f32", GGML_TYPE_F32);
            } else if (gate || up) {
                if (t->op != GGML_OP_MUL_MAT) throw std::runtime_error("unexpected projection");
                save(t->src[0], up ? "up.q4k" : "gate.q4k", GGML_TYPE_Q4_K);
                if (up) save(t->src[1], "input.f32", GGML_TYPE_F32);
            } else save(t, "swiglu.f32", GGML_TYPE_F32);
            return true;
        }
        const bool residual = name.find("attn_residual-"sv) == 0;
        const bool layer_end = name.find("l_out-"sv) == 0;
        if (ask) {
            if (t->op == GGML_OP_GATED_DELTA_NET) p.recurrent = true;
            if (t->op == GGML_OP_MUL_MAT && ggml_is_quantized(t->src[0]->type))
                p.weight_bytes += ggml_nbytes(t->src[0]);
            return residual || layer_end || name == "result_output";
        }
        auto now = Clock::now();
        const char *group = residual ? (p.recurrent ? "recurrent" : "attention")
                                   : (layer_end ? "feed_forward" : "output");
        auto &g = p.groups[group];
        g.calls++;
        g.ms += std::chrono::duration<double, std::milli>(now - p.start).count();
        g.bytes += p.weight_bytes;
        p.weight_bytes = 0;
        p.recurrent = false;
        p.start = now;
        return true;
    }
};

int main(int argc, char **argv) try {
    const auto mode = argc==4 ? std::string_view(argv[3]) : ""sv;
    const bool head = mode=="--q6" || mode=="--q6-four";
    if (argc < 2 || argc > 4 || (argc == 4 && !head && mode!="--pair" && mode!="--four"))
        throw std::runtime_error("metal-profile MODEL [CAPTURE_DIR [--pair|--q6|--four|--q6-four]] < request.json");
    json request;
    std::cin >> request;
    auto prompt = request.at("prompt").get<std::vector<llama_token>>();
    auto output = request.at("tokens").get<std::vector<llama_token>>();
    constexpr int steps = 16;
    if (prompt.empty() || output.size() < steps + 2) throw std::runtime_error("short request");
    ggml_backend_load_all();
    llama_backend_init();
    ggml_backend_dev_t devices[] = {ggml_backend_dev_by_name("MTL0"), nullptr};
    if (!devices[0]) throw std::runtime_error("Metal unavailable");
    auto mp = llama_model_default_params();
    mp.devices = devices;
    mp.n_gpu_layers = 999;
    auto model = llama_model_load_from_file(argv[1], mp);
    if (!model) throw std::runtime_error("model load failed");
    const int vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    json result = {{"task", request.at("task")}, {"steps", steps}};
    for (bool trace : {false, true}) {
        if (argc >= 3 && !trace) continue;
        Profile p;
        p.head = head;
        if (argc == 4) p.capture_tokens = mode=="--four" || mode=="--q6-four" ? 4 : 2;
        auto cp = llama_context_default_params();
        cp.n_ctx = 4096;
        cp.n_threads = cp.n_threads_batch = 4;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        if (trace) {
            cp.cb_eval = Profile::visit;
            cp.cb_eval_user_data = &p;
        }
        auto ctx = llama_init_from_model(model, cp);
        if (!ctx) throw std::runtime_error("context creation failed");
        auto batch = llama_batch_ext_init(ctx);
        if (!batch) throw std::runtime_error("batch creation failed");
        llama_pos pos = 0;
        auto evaluate = [&](const llama_token *tokens, int n, int expected) {
            llama_batch_ext_clear(batch);
            for (int i = 0; i < n; ++i) {
                int idx = llama_batch_ext_add_token(batch, 0, tokens[i]);
                if (idx < 0 || !llama_batch_ext_set_pos(batch, idx, &pos))
                    throw std::runtime_error("invalid token or position");
                ++pos;
            }
            const int count = p.capture ? p.capture_tokens : 1;
            for (int i = n - count; i < n; ++i)
                if (!llama_batch_ext_set_output_logits(batch, i, true))
                    throw std::runtime_error("cannot request logits");
            p.start = Clock::now();
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)) throw std::runtime_error("decode failed");
            for (int i = 0; i < count; ++i) {
                auto logits = llama_get_logits_ith(ctx, i - count);
                if (!logits || std::max_element(logits, logits + vocab) - logits !=
                                   (i + 1 == count ? expected : output[i + 1]))
                    throw std::runtime_error("greedy choice differed from saved request");
            }
        };
        evaluate(prompt.data(), prompt.size(), output[0]);
        if (argc >= 3) p.capture = argv[2];
        evaluate(output.data(), p.capture_tokens, output[p.capture_tokens]);
        if (p.capture) {
            if (p.saved != (head ? 2 : 4)) throw std::runtime_error("incomplete capture");
            result["steps"] = p.capture_tokens;
            result["token"] = output[0];
            if (p.capture_tokens == 2) result["second_token"] = output[1];
            result["next_token"] = output[p.capture_tokens];
            llama_batch_ext_free(batch);
            llama_free(ctx);
            continue;
        }
        p = {};
        auto start = Clock::now();
        for (int i = 1; i <= steps; ++i) evaluate(&output[i], 1, output[i + 1]);
        result[trace ? "split_ms" : "ordinary_ms"] =
            std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        for (auto &[name, g] : p.groups)
            result["groups"][name] = {{"calls", g.calls}, {"ms", g.ms}, {"quant_weight_bytes", g.bytes}};
        llama_batch_ext_free(batch);
        llama_free(ctx);
    }
    std::cout << result.dump(2) << '\n';
    llama_model_free(model);
    llama_backend_free();
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
