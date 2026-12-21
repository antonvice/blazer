#pragma once

#include <algorithm>
#include <cstdint>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

// GGUF merge ranks are dense ordinals. Keep the two strings in one byte array
// and store only rank IDs in the probe table. Duplicate pairs keep their first rank.
class lab_bpe_ranks {
    struct bounds { size_t start, split; };
    std::string bytes;
    std::vector<bounds> offsets;
    std::vector<int32_t> slots;
    size_t used = 0;
    int32_t last = -1;

    std::string_view left(int32_t id) const {
        const auto & b = offsets[id];
        return {bytes.data() + b.start, b.split - b.start};
    }
    std::string_view right(int32_t id) const {
        const auto & b = offsets[id];
        return {bytes.data() + b.split, offsets[id + 1].start - b.split};
    }
    size_t slot(std::string_view a, std::string_view b) const {
        const size_t mask = slots.size() - 1;
        size_t i = (std::hash<std::string_view>{}(a) ^ (std::hash<std::string_view>{}(b) << 1)) & mask;
        while (slots[i] >= 0 && (left(slots[i]) != a || right(slots[i]) != b)) i = (i + 1) & mask;
        return i;
    }

public:
    template <class GetMerge>
    void load(size_t count, GetMerge get) {
        if (count > size_t(std::numeric_limits<int32_t>::max())) {
            throw std::length_error("too many BPE merge ranks");
        }
        size_t capacity = 1;
        while (capacity < count + count / 2 + 1) capacity *= 2;
        slots.assign(capacity, -1);
        offsets.resize(count + 1);
        last = -1;
        used = 0;
        bytes.clear();
        size_t length = 0;
        for (size_t i = 0; i < count; ++i) {
            const std::string_view merge = get(i);
            if (merge.size() > bytes.max_size() - length) throw std::length_error("BPE merges too large");
            length += merge.size();
        }
        bytes.reserve(length);
        for (size_t i = 0; i < count; ++i) {
            const std::string_view word = get(i);
            // Identical to the pinned parser, including its empty pair for a malformed entry.
            const size_t sep = word.find(' ', 1);
            const size_t start = bytes.size();
            if (sep != word.npos) {
                bytes.append(word.data(), sep);
                bytes.append(word.data() + sep + 1, word.size() - sep - 1);
            }
            offsets[i] = {start, start + (sep == word.npos ? 0 : sep)};
            offsets[i + 1].start = bytes.size();
            const auto rank = static_cast<int32_t>(i);
            auto & id = slots[slot(left(rank), right(rank))];
            if (id < 0) { id = rank; last = rank; ++used; }
        }
    }

    size_t size() const { return used; }
    int32_t find(std::string_view a, std::string_view b) const {
        return slots.empty() ? -1 : slots[slot(a, b)];
    }
    std::vector<std::string> merges() const {
        std::vector<std::string> result(size_t(last + 1));
        for (int32_t id : slots) {
            if (id < 0) continue;
            result[id].append(left(id)).append(" ").append(right(id));
        }
        return result;
    }
};
