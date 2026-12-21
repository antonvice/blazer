// The tied input embedding still uses canonical GGUF rows for GET_ROWS. Its
// output projection can reuse this extra file-backed SDOT layout for decode.
static bool lab_q6_head(const ggml_tensor * t) {
    static const bool enabled = !getenv("LAB_Q6_HEAD") || strcmp(getenv("LAB_Q6_HEAD"), "0") != 0;
    return enabled && cache_dir() && t->type == GGML_TYPE_Q6_K && t->ne[0] % 256 == 0 &&
        t->ne[1] >= 65536 && t->ne[1] % 8 == 0 && t->ne[2] == 1 && t->ne[3] == 1 &&
        (strcmp(t->name, "token_embd.weight") == 0 || strcmp(t->name, "output.weight") == 0) &&
        ggml_cpu_has_matmul_int8();
}

static size_t head_offset(const ggml_tensor * t) {
    static const size_t page = size_t(sysconf(_SC_PAGESIZE));
    return GGML_PAD(ggml_nbytes(t), page);
}
static size_t head_bytes(const ggml_tensor * t) {
    return size_t(t->ne[0] / 256) * size_t(t->ne[1] / 8) * 2192;
}
static size_t lab_repack_alloc_size(ggml_backend_buffer_type_t, const ggml_tensor * t) {
    return lab_q6_head(t) ? head_offset(t) + head_bytes(t) : ggml_nbytes(t);
}

static void lab_expand_head(ggml_tensor * t, const std::string & primary_path) {
    ggml_tensor view = *t;
    view.data = static_cast<char *>(t->data) + head_offset(t);
    const auto size = head_bytes(t);
    auto path = primary_path.empty() ? std::string() : primary_path + ".sdot";
    if (!path.empty() && load_packed(path, &view, size)) return;
    const auto * src = static_cast<const uint8_t *>(t->data);
    auto * dst = static_cast<uint8_t *>(view.data);
    for (size_t b = 0; b < size / 2192; ++b, src += 1680, dst += 2192) {
        memcpy(dst, src, 144); // eight FP16 superblock factors and sixteen scales per row
        for (int group = 0; group < 16; ++group) {
            const int half = group / 8, sb = group % 4, high = (group % 8) / 4;
            for (int word = 0; word < 4; ++word) for (int row = 0; row < 8; ++row) {
                for (int byte = 0; byte < 4; ++byte) {
                    int stripe = (4*word + byte) / 8, lane = (4*word + byte) % 8;
                    int offset = stripe*64 + row*8 + lane;
                    unsigned lo = src[144 + half*512 + sb*128 + offset];
                    unsigned hi = src[1168 + half*256 + (sb%2)*128 + offset] >> (2*(sb/2));
                    int q = high ? ((lo >> 4) | (hi & 48)) : ((lo & 15) | ((hi & 3) << 4));
                    dst[144 + group*128 + word*32 + row*4 + byte] = uint8_t(q-32);
                }
            }
        }
    }
    if (!path.empty()) save_packed(path, &view, size);
}
