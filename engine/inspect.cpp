#include "gguf.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "json.hpp"

#include <array>
#include <iostream>
#include <map>
#include <memory>
#include <string>

int main(int argc, char **argv) {
    if (argc < 2) return 2;
    std::string arch, nextn_prefix;
    uint32_t context_train = 0, blocks = 0, mtp_layers = 0;
    uint32_t experts = 0, selected = 0, shared_width = 0;
    bool causal = true;
    const std::array<const char *, 3> head_names = {"eh_proj.weight", "hnorm.weight", "enorm.weight"};
    std::array<bool, 3> head_found{};
    std::map<std::string, int> formats;

    for (int shard = 1; shard < argc; ++shard) {
        std::unique_ptr<gguf_context, decltype(&gguf_free)> ctx(
            gguf_init_from_file(argv[shard], {true, nullptr}), gguf_free);
        if (!ctx) return 1;
        if (shard == 1) {
            const auto arch_key = gguf_find_key(ctx.get(), "general.architecture");
            if (arch_key < 0 || gguf_get_kv_type(ctx.get(), arch_key) != GGUF_TYPE_STRING) return 1;
            arch = gguf_get_val_str(ctx.get(), arch_key);
            auto u32 = [&](const char *key) {
                const auto id = gguf_find_key(ctx.get(), (arch + "." + key).c_str());
                return id >= 0 && gguf_get_kv_type(ctx.get(), id) == GGUF_TYPE_UINT32
                    ? gguf_get_val_u32(ctx.get(), id) : 0u;
            };
            const auto id = gguf_find_key(ctx.get(), (arch + ".attention.causal").c_str());
            causal = id < 0 || (gguf_get_kv_type(ctx.get(), id) == GGUF_TYPE_BOOL &&
                                 gguf_get_val_bool(ctx.get(), id));
            context_train = u32("context_length");
            blocks = u32("block_count");
            experts = u32("expert_count");
            selected = u32("expert_used_count");
            shared_width = u32("expert_shared_feed_forward_length");
            mtp_layers = u32("nextn_predict_layers");
            if (mtp_layers == 1 && blocks > mtp_layers) {
                nextn_prefix = "blk." + std::to_string(blocks - mtp_layers) + ".nextn.";
            }
        }
        for (int64_t i = 0; i < gguf_get_n_tensors(ctx.get()); ++i) {
            ++formats[ggml_type_name(gguf_get_tensor_type(ctx.get(), i))];
        }
        // Split GGUFs store model metadata in shard one and can store the
        // NextN projection and its norms in any of the remaining shards.
        if (!nextn_prefix.empty()) {
            for (size_t i = 0; i < head_names.size(); ++i) {
                head_found[i] |= gguf_find_tensor(ctx.get(), (nextn_prefix + head_names[i]).c_str()) >= 0;
            }
        }
    }

    nlohmann::json gpu = nlohmann::json::array();
    ggml_backend_load_all();
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_props props{};
        ggml_backend_dev_get_props(ggml_backend_dev_get(i), &props);
        if ((props.type == GGML_BACKEND_DEVICE_TYPE_GPU || props.type == GGML_BACKEND_DEVICE_TYPE_IGPU)
                && props.name && *props.name && props.memory_total) {
            gpu.push_back({{"id", props.name}, {"description", props.description},
                           {"free", props.memory_free}, {"total", props.memory_total}});
        }
    }
    const bool mtp = head_found[0] && head_found[1] && head_found[2];
    nlohmann::json meta = {{"architecture", arch}, {"causal", causal}, {"blocks", blocks},
                                {"context_train", context_train}, {"mtp", mtp},
                                {"formats", formats}, {"gpu", gpu}};
    if (experts || selected) {
        meta["moe"] = {{"experts", experts}, {"per_token", selected}, {"shared_ffn_width", shared_width}};
    }
    std::cout << meta.dump() << '\n';
}
