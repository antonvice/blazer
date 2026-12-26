// Diagnostic build only. Run after verified uploads, before this layer is submitted.
// Both arms rewrite identical weights to the same slots. No routing edits.
if (n_tokens == 1 && routes && routes->request > 1) {
    static FILE * out = fopen(getenv("BLAZER_PAIRS"), "w");
    GGML_ASSERT(out && reader && reader->ok && !reader->limit && !reader->pending &&
                !reader->prompt_ahead && cpu.empty() && n_used == 8);
    static uint32_t rng = 32401577;
    rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
    const int probe = ids[rng & 7], first = (rng >> 8) & 1;
    int64_t us[2];
    const auto start_bytes = reader->bytes;
    for (int arm : {first, 1-first}) {
        for (size_t ip = 0; ip < l.experts.size(); ++ip) {
            auto * w = l.experts[ip];
            const auto stride = w->nb[2];
            auto add = [&](int e) {
                int s = g.lru.slot_map[l.owner][e];
                GGML_ASSERT(s >= 0 && s < g.n_slots);
                uploads.push_back({g.banks[ip], s*stride, (const uint8_t *)w->data + e*stride, stride});
            };
            for (auto f : fills) if (f.expert != probe) add(f.expert);
            if (arm) add(probe);
        }
        const auto t = ggml_time_us();
        if (!uploads.empty()) reader->upload(backend, uploads, true);
        ggml_backend_synchronize(backend);
        us[arm] = ggml_time_us()-t;
        uploads.clear();
    }
    GGML_ASSERT(reader->ok && reader->bytes > start_bytes);
    fprintf(out,"%zu,%d,%d,%d,%zu,%lld,%lld", routes->request-2,il,probe,first,fills.size(),
            (long long)us[0],(long long)us[1]);
    for (int e : ids) fprintf(out,",%d",e);
    fprintf(out,"\n");
}
