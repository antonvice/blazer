#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

// One instance per llama context. Blazer serializes requests (-np 1).
struct blazer_routes {
    struct expert {
        size_t count = 0, request = 0, token = 0;
    };
    struct layer {
        size_t token = 0;
        std::vector<expert> uses;
    };
    std::vector<layer> history;
    size_t request = 1, selections = 0, repeated = 0, reused = 0, retained = 0;
    size_t hits = 0, misses = 0, uploaded = 0, batch_bytes = 0;
    size_t batch_hits = 0, batch_misses = 0, upload_us = 0, batch_us = 0;

    size_t all_hits = 0, hit_us = 0, cold_calls = 0, cold_us = 0, prompt_us = 0;

    void readback(int64_t tokens, bool resident, int64_t us) {
        if (tokens > 1) prompt_us += us;
        else if (resident) { ++all_hits; hit_us += us; }
        else { ++cold_calls; cold_us += us; }
    }

    void observe(int il, int experts, const int32_t * slots, int capacity,
                 const std::vector<int32_t> & ids, int width) {
        if (history.size() <= size_t(il)) history.resize(il + 1);
        auto & l = history[il];
        l.uses.resize(experts);
        for (size_t i = 0; i < ids.size(); ++i) {
            if (i % width == 0) ++l.token;
            const int e = ids[i];
            if (e < 0 || e >= experts) continue; // backend validates before planning
            auto & u = l.uses[e];
            if (u.request == request) {
                repeated += u.token + 1 == l.token;
            } else if (u.request) {
                ++reused;
                retained += slots[e] < capacity;
            }
            u.request = request;
            u.token = l.token;
            ++u.count;
            ++selections;
        }
    }

    void finish() {
        std::string hot;
        for (size_t i = 0; i < history.size(); ++i) {
            const auto & uses = history[i].uses;
            if (uses.empty()) continue;
            auto top = std::max_element(uses.begin(), uses.end(), [](const expert & a, const expert & b) { return a.count < b.count; });
            hot += " hot" + std::to_string(i) + "=" + std::to_string(top - uses.begin()) + "/" + std::to_string(top->count);
        }
        std::fprintf(stderr, "blazer-moe request=%zu selections=%zu adjacent=%zu prior_request=%zu retained=%zu hits=%zu misses=%zu uploaded=%zu "
            "batch_bytes=%zu batch_hits=%zu batch_misses=%zu upload_us=%zu batch_us=%zu%s\n",
            request++, selections, repeated, reused, retained, hits, misses, uploaded, batch_bytes,
            batch_hits, batch_misses, upload_us, batch_us, hot.c_str());
        std::fprintf(stderr, "blazer-readback request=%zu all_hits=%zu hit_us=%zu cold_calls=%zu cold_us=%zu prompt_us=%zu\n",
                     request - 1, all_hits, hit_us, cold_calls, cold_us, prompt_us);
        all_hits = hit_us = cold_calls = cold_us = prompt_us = 0;
        batch_hits = batch_misses = upload_us = batch_us = 0;
        selections = repeated = reused = retained = hits = misses = uploaded = batch_bytes = 0;
    }
};

extern "C" int32_t blazer_predict(const float *, const int64_t *, const int32_t *,
                                 int32_t, int64_t, int32_t, const int32_t *, int32_t,
                                 const int32_t *, int32_t, int32_t, float *, int32_t, int32_t *);
extern "C" int32_t blazer_victim(const int32_t *, const int32_t *, const int32_t *, const uint32_t *,
                                const int64_t *, const int64_t *, int32_t, int32_t, uint32_t, int32_t, int64_t);
extern "C" void blazer_prompt_scores(const int32_t *, int32_t, int32_t, int32_t, float *, float *, float *, int32_t);
extern "C" int32_t blazer_bank_count(int32_t, int32_t, uint64_t, uint64_t);
extern "C" void blazer_time_scores(const int32_t *, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t *, float *, float *);
