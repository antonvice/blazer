// Per-request state for a single greedy MTP sequence. All timing uses the
// existing synchronization points. No additional GPU fences are needed.
extern "C" float lab_mtp_margin(float, float, int32_t, int32_t, float, float, float, int32_t);

struct lab_mtp_cost {
    int attempts[3] = {}, hits[3] = {}, passes = 0;
    int64_t start = 0, ready = 0, elapsed = 0;
    float draft = 0, verify[3] = {}, pooled = 0;
    bool full = false;
    int limit = 0, width = 0;
    float prefix = 1, expected = 1, confidence[3] = {}, margin[2] = {};

    void begin(int cap, bool use_full) {
        if (full != use_full) *this = {};
        full = use_full;
        limit = cap;
        width = 0;
        margin[0] = margin[1] = 0;
        prefix = expected = 1;
        elapsed = ready = 0;
        start = ggml_time_us();
    }

    bool stop(float probability) {
        confidence[width++] = probability;
        prefix *= probability;
        expected += prefix;
        if (width >= limit) return true;
        // The pilot could strand a wide draft behind a stale, expensive
        // verification sample. Pool target costs and periodically refresh
        // the conditional acceptance of later positions in the new policy.
        if (lab_cost_pilot && passes < 3) return width >= 3-passes;
        if (!lab_cost_pilot && (passes < 3 || passes%12 == 0)) return false;
        const auto now = lab_cost_pilot ? verify[width-1] : pooled;
        const auto next = lab_cost_pilot ? verify[width] : pooled;
        if (now <= 0 || next <= 0 || draft <= 0) return false;
        margin[width-1] = lab_mtp_margin(prefix, expected, hits[width], attempts[width],
                                         draft, now, next, width);
        return margin[width-1] <= 0;
    }

    void verified(int rows) {
        if (ready && rows == width+1) elapsed = ggml_time_us() - ready;
    }

    static float smooth(float prev, float value) {
        if (prev <= 0) return value;
        return prev + 0.25f * (std::clamp(value, prev*0.5f, prev*2.0f) - prev);
    }

    void accept(int kept) {
        if (!ready || !elapsed || !width || kept > width) return;
        const auto us = ready-start;
        if (getenv("LAB_COST_TRACE")) {
            fprintf(stderr, "LAB_COST [%d,%d,%d,%d,%d,%lld,%lld,%.8g,%.8g,%.8g,%.8g,%.8g]\n",
                    passes, int(full), limit, width, kept, (long long)us, (long long)elapsed,
                    confidence[0], width>=2?confidence[1]:0, width==3?confidence[2]:0,
                    passes>=3 && limit>1?margin[0]:0, passes>=3 && limit>2 && width>=2?margin[1]:0);
        }
        draft = smooth(draft, float(us)/width);
        if (lab_cost_pilot) verify[width-1] = smooth(verify[width-1], float(elapsed));
        else pooled = smooth(pooled, float(elapsed));
        // The outcome after a rejected prefix is unobserved.
        for (int i=0;i<width && i<=kept;++i) {
            attempts[i]++;
            hits[i] += kept>i;
        }
        passes++;
        ready = 0;
    }
};
