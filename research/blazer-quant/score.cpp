// Score sampled GGUF rows with the pinned ggml codecs. No inference or Metal initialization.
#include "file.h"

// Check the actual export, including alignment, unselected tensors and GGUF metadata.
static void audit(int argc, char ** argv) {
    if (argc < 5) throw runtime_error("Use score --audit types.txt FILE_BYTES shard1.gguf [...]");
    ifstream rules(argv[2]);
    string rule, budget(argv[3]);
    set<string> pending, seen;
    while (rules >> rule)
        if (!pending.insert(rule).second) throw runtime_error("Repeated override " + rule);
    if (pending.empty() || budget.empty() || budget.find_first_not_of("0123456789") != string::npos)
        throw runtime_error("Missing rules or invalid byte budget");
    const auto limit = stoull(budget);
    uint64_t bytes = 0, selected = 0;
    const size_t count = pending.size();
    for (int i = 4; i < argc; ++i) {
        File file(argv[i]);
        auto * doc = file.doc;
        const auto size = file.require_shard(i-4, argc-4, &seen);
        if (size > limit-bytes) throw runtime_error("Full GGUF exceeds byte budget");
        bytes += size;
        for (int64_t j = 0; j < gguf_get_n_tensors(doc); ++j) {
            auto length = gguf_get_tensor_size(doc,j);
            string key = "^";
            for (char c : string(gguf_get_tensor_name(doc,j))) {
                if (c == '.') key += '\\';
                key += c;
            }
            key += "$=";
            if (pending.erase(key + ggml_type_name(gguf_get_tensor_type(doc,j)))) selected += length;
        }
    }
    if (!pending.empty()) throw runtime_error("Unmatched export rule " + *pending.begin());
    cout << count << " matched rules, " << selected << " selected matrix bytes, " << bytes << " total file bytes\n";
}

struct Score {
    ggml_type type;
    double sum = 0, tail = 0;
};

static int score_file(File &weights, File &importance, bool iq) {
    int scored = 0;
    for (int64_t i = 0; i < gguf_get_n_tensors(weights.doc); ++i) {
        string name = gguf_get_tensor_name(weights.doc, i);
        auto * t = ggml_get_tensor(weights.meta, name.c_str());
        if (!t || name.find("blk.") != 0 || name.size() < 7 || name.substr(name.size()-7) != ".weight" ||
            name.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789_.") != string::npos ||
            t->ne[0] % 256 || t->ne[1] < 32 || t->ne[3] != 1 ||
            !ggml_get_tensor(importance.meta, (name + ".in_sum2").c_str())) continue;
        if (t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_F16 && t->type != GGML_TYPE_BF16)
            throw runtime_error("Expected original floating weights for " + name);
        const auto cols = t->ne[0], rows = t->ne[1], experts = t->ne[2];
        if (cols <= 0 || cols > 1048576 || experts <= 0 || experts > 65536)
            throw runtime_error("Invalid dimensions for " + name);
        vector<float> counts(experts), imp(cols), row(cols), decoded(cols);
        vector<uint16_t> half(cols);
        vector<unsigned char> packed(cols);
        importance.floats(name+".counts", experts, 0, counts);
        vector<Score> scores{{GGML_TYPE_Q3_K},{GGML_TYPE_Q4_K},{GGML_TYPE_Q5_K},{GGML_TYPE_Q6_K}};
        if (iq) scores.insert(scores.end(), {{GGML_TYPE_IQ2_XXS},{GGML_TYPE_IQ2_XS},{GGML_TYPE_IQ2_S},
                                             {GGML_TYPE_IQ3_XXS},{GGML_TYPE_IQ3_S}});
        double total = 0;
        for (int64_t e = 0; e < experts; ++e) {
            if (!(counts[e] > 0) || !isfinite(counts[e])) throw runtime_error("Uncalibrated expert in " + name);
            importance.floats(name+".in_sum2", cols*experts, e*cols, imp);
            for (auto & v : imp) {
                v /= counts[e];
                if (!isfinite(v) || v < 0) throw runtime_error("Bad importance for " + name);
            }
            vector<double> losses(scores.size());
            double energy = 0;
            for (int j = 0; j < 16; ++j) {
                const int64_t index = e*rows + (2*j + 1)*rows/32;
                if (t->type == GGML_TYPE_F32) weights.read(name, index*cols*4, row.data(), cols*4);
                else {
                    weights.read(name, index*cols*2, half.data(), cols*2);
                    if (t->type == GGML_TYPE_F16) ggml_fp16_to_fp32_row(half.data(), row.data(), cols);
                    else ggml_bf16_to_fp32_row(reinterpret_cast<ggml_bf16_t *>(half.data()), row.data(), cols);
                }
                for (int k = 0; k < cols; ++k) {
                    if (!isfinite(row[k])) throw runtime_error("Invalid weight");
                    energy += double(imp[k])*row[k]*row[k];
                }
                for (size_t q = 0; q < scores.size(); ++q) {
                    const auto type = scores[q].type;
                    if (ggml_quantize_chunk(type, row.data(), packed.data(), 0, 1, cols, imp.data()) != ggml_row_size(type, cols))
                        throw runtime_error("Invalid encoded row size");
                    ggml_get_type_traits(type)->to_float(packed.data(), decoded.data(), cols);
                    for (int k = 0; k < cols; ++k) {
                        double diff = double(row[k]) - decoded[k];
                        losses[q] += double(imp[k])*diff*diff;
                    }
                }
            }
            if (!(energy > 0) || !isfinite(energy)) throw runtime_error("No activation energy for " + name);
            for (size_t q = 0; q < scores.size(); ++q) {
                double error = losses[q]/energy;
                if (!isfinite(error)) throw runtime_error("Non-finite reconstruction error");
                scores[q].sum += counts[e]*error;
                scores[q].tail = max(scores[q].tail, error);
            }
            total += counts[e];
        }
        for (auto s : scores) {
            cout << name << ' ' << ggml_type_name(s.type) << ' ' << ggml_row_size(s.type,cols)*rows*experts
                 << ' ' << s.sum/total << ' ' << s.tail << '\n';
        }
        ++scored;
    }
    return scored;
}

int main(int argc, char ** argv) try {
    set<string> seen;
    if (argc >= 3 && string(argv[1]) == "--inventory") {
        for (int i = 2; i < argc; ++i) {
            File f(argv[i]);
            f.require_shard(i-2, argc-2, &seen);
            for (int64_t j = 0; j < gguf_get_n_tensors(f.doc); ++j)
                cout << gguf_get_tensor_name(f.doc,j) << ' ' << ggml_type_name(gguf_get_tensor_type(f.doc,j))
                     << ' ' << gguf_get_tensor_size(f.doc,j) << '\n';
        }
        return 0;
    }
    if (argc > 1 && string(argv[1]) == "--audit") { audit(argc, argv); return 0; }
    const bool iq = argc > 1 && string(argv[argc-1]) == "--iq";
    if (iq) --argc;
    if (argc < 3) throw runtime_error("Use score original.gguf [more shards...] imatrix.gguf [--iq]");
    File importance(argv[argc-1]);
    importance.require_shard();
    int scored = 0;
    for (int i = 1; i < argc-1; ++i) {
        File weights(argv[i]);
        weights.require_shard(i-1, argc-2, &seen);
        scored += score_file(weights, importance, iq);
    }
    if (!scored) throw runtime_error("No eligible calibrated matrices");
    cout << "# complete " << scored << '\n';
} catch (const exception & e) {
    cerr << e.what() << '\n';
    return 1;
}
