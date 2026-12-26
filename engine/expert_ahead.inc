// Included inside moe_cache_reader. Reuse the existing aligned ring and read
// workers between two verified lookups. No cache slot is assigned speculatively.
ggml_backend_t pending = nullptr;
const bool join = std::getenv("BLAZER_JOIN_READS") && std::atoi(std::getenv("BLAZER_JOIN_READS")) == 1;
bool batch_upload = false;
size_t combined = 0, batch_combined = 0;
const bool parallel = !std::getenv("BLAZER_STAGED");
// Keep the 64-token decay experimental. It moved more weights on extended chats.
const char * policy = std::getenv("BLAZER_SSD_RESIDENCY");
const bool residency = policy && std::atoi(policy) == 1;
size_t reads = 0, batch_reads = 0, batch_guesses = 0, batch_used = 0, ready_used = 0;
const char * mode = std::getenv("BLAZER_PROMPT_POLICY");
const int prompt_policy = mode ? std::clamp(std::atoi(mode), 0, 2) : 0;
const char * ahead = std::getenv("BLAZER_PROMPT_AHEAD");
const int prompt_ahead = ahead ? std::clamp(std::atoi(ahead), 0, 8) : 0;
bool prompt_pending = false;

struct price_history {
    std::vector<int32_t> last;
    std::vector<float> gaps;
    int step = 0;
};
std::vector<price_history> costs;
std::vector<float> price_ms;
size_t priced = 0, promotions = 0;

const float * price(int il, int depth, const std::vector<int32_t> & ids, int experts) {
    if (costs.empty()) costs.resize(depth);
    auto & h = costs[il];
    h.last.resize(experts);
    h.gaps.resize(4*experts);
    price_ms.resize(experts);
    blazer_time_scores(ids.data(), ids.size(), experts, ++h.step, il, depth,
                       h.last.data(), h.gaps.data(), price_ms.data());
    priced += ids.size();
    return price_ms.data();
}

struct profile {
    std::vector<float> ema, priority;
};
std::vector<profile> profiles;
std::vector<float> credit;

const float * learn(int il, const std::vector<int32_t> & ids, int n, int width, int experts) {
    if (profiles.size() <= size_t(il)) profiles.resize(il + 1);
    auto & p = profiles[il];
    p.ema.resize(experts);
    p.priority.resize(experts);
    credit.resize(experts);
    blazer_prompt_scores(ids.data(), n, width, experts, p.ema.data(), p.priority.data(), credit.data(), prompt_policy == 2);
    return credit.data();
}

// Only stage nonresident candidates. Never update the slot map from a prediction.
void anticipate(ggml_backend_t backend, int il, const std::vector<ggml_tensor *> & weights,
                const int32_t * slots, int capacity, int experts) {
    if (pending || profiles.size() <= size_t(il)) return;
    const auto & ranks = profiles[il].priority;
    if (ranks.size() != size_t(experts)) return;
    int best[8], count = 0;
    for (int e = 0; e < experts; ++e) {
        if (slots[e] < capacity) continue;
        int i = count;
        while (i > 0 && ranks[e] > ranks[best[i-1]]) {
            if (i < prompt_ahead) best[i] = best[i-1];
            --i;
        }
        if (i < prompt_ahead) {
            best[i] = e;
            count = std::min(count + 1, prompt_ahead);
        }
    }
    const auto before = guessed;
    for (int i = 0; i < count; ++i) forecast(backend, weights, best[i]);
    batch_guesses += guessed - before;
    prompt_pending = pending != nullptr;
    start_forecast();
}
size_t shared_bytes = 0, issued = 0, guessed = 0, used = 0, early = 0, rounds = 0;
const char * depth = std::getenv("BLAZER_LOOKAHEAD");
const int limit = depth ? std::clamp(std::atoi(depth), 0, 8) : 0;
bool paused = false;
const bool adaptive = std::getenv("BLAZER_ADAPT_READS") != nullptr;

// Bounded history of adjacent-layer routes. Never train on a guess.
struct transitions {
    std::vector<int32_t> pairs;
    int width = 0, cursor = 0;
};
std::vector<transitions> history;
std::vector<float> scores;
std::vector<int32_t> previous;
int previous_layer = -1, previous_width = 0;

void observe(int il, const std::vector<int32_t> & ids, int width) {
    if (history.size() <= size_t(il)) history.resize(il + 1);
    if (il > 0 && il == previous_layer + 1 && width == previous_width && ids.size() == previous.size()) {
        auto & h = history[il-1];
        if (h.width != width) h = {{}, width, 0};
        for (size_t i = 0; i < ids.size(); i += width) {
            size_t pos = 2*width*h.cursor;
            if (pos == h.pairs.size()) h.pairs.resize(pos + 2*width);
            std::copy_n(previous.data()+i, width, h.pairs.data()+pos);
            std::copy_n(ids.data()+i, width, h.pairs.data()+pos+width);
            h.cursor = (h.cursor + 1) % 128;
        }
    }
    previous = ids;
    previous_layer = il;
    previous_width = width;
}

void end_request(bool report) {
    if (priced && report) fprintf(stderr, "blazer-time scored=%zu promoted=%zu\n", priced, promotions);
    costs.clear();
    priced = promotions = 0;
    if (report) {
        fprintf(stderr, "blazer-predict guessed_bytes=%zu used_bytes=%zu early_bytes=%zu paused=%d aligned_bytes=%zu shared_bytes=%zu reads=%zu batch_reads=%zu batch_guesses=%zu batch_used=%zu ready_used=%zu combined=%zu batch_combined=%zu\n",
                guessed, used, early, int(paused), issued, shared_bytes, reads, batch_reads, batch_guesses, batch_used, ready_used, combined, batch_combined);
    }
    combined = batch_combined = 0;
    reads = batch_reads = batch_guesses = batch_used = ready_used = 0;
    shared_bytes = issued = guessed = used = early = rounds = 0;
    previous_layer = -1;
    paused = false;
}

void forecast(ggml_backend_t backend, const std::vector<ggml_tensor *> & weights, int expert) {
    if (!ok || !stages.count(backend)) return;
    stage & st = stages.at(backend);
    if (!pending) pieces.clear();
    for (auto * w : weights) {
        const auto * src = (const uint8_t *) w->data + expert*w->nb[2];
        const auto * f = find(src, w->nb[2]);
        if (!f) continue;
        for (size_t done = 0; done < w->nb[2]; ) {
            if (pieces.size() == st.slots.size()) return;
            auto & s = st.slots[(st.next + pieces.size()) % st.slots.size()];
            // Don't stall current-layer work just to make room for a guess.
            if (s.busy) return;
            const size_t off = src + done - f->addr;
            const size_t skew = off % f->align, start = off - skew;
            const size_t n = std::min(w->nb[2] - done, slot_size - skew);
            const size_t read = GGML_PAD(n+skew, f->align);
            pieces.push_back({f->fd, start, read, std::min(read, f->size-start), f->align,
                              s.data, nullptr, 0, src+done, skew, n});
            pending = backend;
            ++reads;
            issued += read;
            guessed += n;
            done += n;
        }
    }
}

void start_forecast() {
    if (!pending) return;
    {
        std::lock_guard<std::mutex> lock(mutex);
        state.assign(pieces.size(), 0);
        n_taken = 0;
        n_ready = pieces.size();
    }
    cv_work.notify_all();
}

void verify_forecast(ggml_backend_t backend, std::vector<range> & actual) {
    if (!pending) return;
    stage & st = stages.at(pending);
    static_assert(n_slots <= 64);
    uint64_t ready = 0;
    {
        std::unique_lock<std::mutex> lock(mutex);
        for (size_t i = 0; i < pieces.size(); i++) {
            if (state[i] == 1) {
                early += pieces[i].n;
                ready |= uint64_t(1) << i;
            }
        }
        cv_done.wait(lock, [&] { return std::find(state.begin(), state.end(), 0) == state.end(); });
    }
    for (size_t i = 0; i < pieces.size(); i++) {
        const piece & p = pieces[i];
        if (pending != backend || state[i] != 1) continue;
        for (range & r : actual) {
            // Only the real router and cache plan supply the source range and destination.
            if (r.src != p.src || r.size < p.n) continue;
            ggml_backend_tensor_set_async(backend, r.dst, p.buf + p.skew, r.offs, p.n);
            auto & s = st.slots[(st.next + i) % st.slots.size()];
            if (s.event) ggml_backend_event_record(s.event, backend);
            s.busy = true;
            r.src += p.n;
            r.offs += p.n;
            r.size -= p.n;
            used += p.n;
            if ((ready >> i) & 1) ready_used += p.n;
            if (prompt_pending) batch_used += p.n;
            bytes += p.n;
            break;
        }
    }
    st.next = (st.next + pieces.size()) % st.slots.size();
    pending = nullptr;
    if (prompt_pending) {
        prompt_pending = false;
        return;
    }
    // Bound speculative bandwidth when a new conversation changes routing.
    if (adaptive && ++rounds >= 32 && used < guessed/4) paused = true;
}
