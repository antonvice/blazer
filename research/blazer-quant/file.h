#pragma once
#include "ggml.h"
#include "gguf.h"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <set>
#include <string>
#include <vector>

using namespace std;

struct File {
    ggml_context * meta = nullptr;
    gguf_context * doc;
    ifstream data;

    explicit File(const char * path): doc(gguf_init_from_file(path, {true, &meta})), data(path, ios::binary) {
        if (!doc || !data) throw runtime_error("Invalid GGUF");
        data.exceptions(ios::badbit | ios::failbit);
    }
    ~File() { gguf_free(doc); ggml_free(meta); }

    uint64_t require_shard(int index = 0, int count = 1, set<string> *seen = nullptr) {
        auto split = [&](const char * key, int fallback) {
            const auto id = gguf_find_key(doc, key);
            if (id < 0) return fallback;
            if (gguf_get_kv_type(doc,id) != GGUF_TYPE_UINT16) throw runtime_error("Invalid shard metadata");
            return int(gguf_get_val_u16(doc,id));
        };
        if (split("split.count",1) != count || split("split.no",count == 1 ? 0 : -1) != index)
            throw runtime_error("Missing or out-of-order shard");
        data.seekg(0,ios::end);
        const uint64_t size = data.tellg();
        const auto body = gguf_get_data_offset(doc);
        for (int64_t j = 0; j < gguf_get_n_tensors(doc); ++j) {
            auto offset = gguf_get_tensor_offset(doc,j);
            if (body > size || offset > size-body || gguf_get_tensor_size(doc,j) > size-body-offset)
                throw runtime_error("Truncated GGUF");
            if (seen && !seen->insert(gguf_get_tensor_name(doc,j)).second)
                throw runtime_error("Duplicate tensor across shards");
        }
        return size;
    }

    void read(const string & name, int64_t offset, void * dst, size_t bytes) {
        auto id = gguf_find_tensor(doc, name.c_str());
        if (id < 0 || offset < 0 || uint64_t(offset) + bytes > gguf_get_tensor_size(doc, id))
            throw runtime_error("Missing or short tensor " + name);
        data.seekg(gguf_get_data_offset(doc) + gguf_get_tensor_offset(doc, id) + offset);
        data.read(static_cast<char *>(dst), bytes);
    }

    void floats(const string & name, int64_t total, int64_t start, vector<float> & out) {
        auto * t = ggml_get_tensor(meta, name.c_str());
        if (!t || t->type != GGML_TYPE_F32 || ggml_nelements(t) != total)
            throw runtime_error("Invalid calibration tensor " + name);
        read(name, start*4, out.data(), out.size()*4);
    }
};
