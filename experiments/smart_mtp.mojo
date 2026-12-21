"""Choose a request-local draft vocabulary and price verified output tokens."""
comptime Tokens = Pointer[Int32, ImmUntrackedOrigin]
comptime Bytes = Pointer[UInt8, ImmUntrackedOrigin]
comptime Mask = Pointer[UInt8, MutUntrackedOrigin]
comptime Rows = Pointer[Int64, MutUntrackedOrigin]


@export("lab_script")
def script(piece: Bytes, size: Int32) abi("C") -> UInt8:
    # A token may start in the middle of a UTF-8 character. Skip fragments,
    # punctuation and ASCII. Treat kana and Han as one overlapping pool.
    for i in range(Int(size)):
        var b = Int(piece.unsafe_load(i))
        if b < 194 or b >= 240:
            continue
        var width = 2 if b < 224 else 3
        if i + width > Int(size):
            break
        var cp = b & (31 if width == 2 else 15)
        for j in range(1, width):
            var c = Int(piece.unsafe_load(i + j))
            if (c & 192) != 128:
                return 0
            cp = (cp << 6) | (c & 63)
        if 0x3040 <= cp <= 0x30FF or 0x3400 <= cp <= 0x9FFF:
            return 1
        if 0xAC00 <= cp <= 0xD7AF or 0x1100 <= cp <= 0x11FF:
            return 2
        if 0x0400 <= cp <= 0x052F:
            return 3
        if 0x0600 <= cp <= 0x06FF:
            return 4
        if 0x0900 <= cp <= 0x097F:
            return 5
        if 0x0E00 <= cp <= 0x0E7F:
            return 6
        if 0x0370 <= cp <= 0x03FF:
            return 7
        if 0x00C0 <= cp <= 0x024F or 0x1E00 <= cp <= 0x1EFF:
            return 8
    return 0


@export("lab_choose_rows")
def choose_rows(
    prompt: Tokens, count: Int32, scripts: Bytes, vocab: Int32,
    member: Mask, rows: Rows, capacity: Int32,
) abi("C") -> Int32:
    # Start with the immutable base set marked as present. Reserve scarce
    # rows for prompt words before filling from the dominant script.
    var used = 0
    var votes = SIMD[DType.int32, 16](0)
    for j in range(Int(count)):
        var t = Int(prompt.unsafe_load(Int(count) - j - 1))
        if t < 0 or t >= Int(vocab):
            continue
        var group = Int(scripts.unsafe_load(t))
        if j < 192 and 0 < group < 16:
            votes[group] += 1
        if used < Int(capacity) and not member.unsafe_load(t):
            rows.unsafe_store(used, Int64(t))
            member.unsafe_store(t, 1)
            used += 1
    var best = 0
    votes[0] = 2
    for i in range(1, 9):
        if votes[i] > votes[best]:
            best = i
    if best:
        for t in range(Int(vocab)):
            if used == Int(capacity):
                break
            if Int(scripts.unsafe_load(t)) == best and not member.unsafe_load(t):
                rows.unsafe_store(used, Int64(t))
                member.unsafe_store(t, 1)
                used += 1
    return Int32(used)


@export("lab_shutdown")
def shutdown(
    single_us: Int64, block_us: Int64, passes: Int32, accepted: Int32
) abi("C") -> Int32:
    # Each verification commits one token in addition to the hits. Avoid
    # switching for a marginal loss or before observing eight full passes.
    if passes < 8 or single_us <= 0 or block_us <= 0:
        return 0
    return Int32(block_us * 100 > single_us * Int64(passes + accepted) * 108)
