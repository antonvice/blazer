#include "dispatch.h"
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>

int lab_use_kernel(lab_op op) {
    static const bool enabled = [] {
        const char *name = std::getenv("LAB_VARIANT");
        return !name || std::strcmp(name, "stock") != 0;
    }();
    static const bool trace = std::getenv("LAB_TRACE") != nullptr;
    static const bool packed = std::getenv("LAB_PACKED_Q4") && std::strcmp(std::getenv("LAB_PACKED_Q4"), "1") == 0;
    static const bool tile = !std::getenv("LAB_DELTA_TILE") || std::strcmp(std::getenv("LAB_DELTA_TILE"), "0") != 0;
    if (op == LAB_DELTA_TILE && !tile) return false;
    if ((op & (LAB_PACKED | LAB_Q4K | LAB_Q5K | LAB_Q6K | LAB_Q8)) && !packed) return false;
    if (enabled && trace) {
        static std::atomic<unsigned> seen{0};
        if (!(seen.load(std::memory_order_relaxed) & op) && !(seen.fetch_or(op) & op)) {
            std::fprintf(stderr, "lab CPU kernel: %s\n",
                    op == LAB_DELTA_TILE ? "delta_tile_128" : op == LAB_DELTA ? "gated_delta" : op == LAB_RMS ? "weighted_rms" : op == LAB_PACKED ? "packed_q4" :
                    op == LAB_Q8 ? "packed_q8" : op == LAB_Q4K ? "packed_q4k" : op == LAB_Q5K ? "packed_q5k" : op == LAB_Q6K ? "packed_q6k" : "q4_two_row");
        }
    }
    return enabled;
}
