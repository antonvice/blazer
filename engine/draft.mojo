"""Propose spans of existing text. Qwen verifies every proposed token."""

comptime Tokens = Pointer[Int32, ImmUntrackedOrigin]
comptime Draft = Pointer[Int32, MutUntrackedOrigin]


@export("lab_draft")
def draft(history: Tokens, count: Int, sampled: Int32, minimum: Int, limit: Int,
          output: Draft) abi("C") -> Int:
    return propose[4](history, count, sampled, minimum, limit, output)


def propose[short_limit: Int](history: Tokens, count: Int, sampled: Int32,
                             minimum: Int, limit: Int, output: Draft) -> Int:
    # 'sampled' follows history[count-1]. Search only positions that have
    # a continuation. Prefer the longest suffix, breaking ties by recency.
    if count < minimum or minimum < 2 or limit < 1:
        return 0
    var best = 0
    var start = 0
    var window = max(32, minimum)
    for end in range(count - 2, minimum - 2, -1):
        if history.unsafe_load(end) != sampled:
            continue
        var matched = 1
        while matched <= end and matched < window:
            if history.unsafe_load(end - matched) != history.unsafe_load(count - matched):
                break
            matched += 1
        if matched > best:
            best = matched
            start = end + 1
            if best == window:
                break
    if best < minimum:
        return 0
    # A short, common phrase can lead into unrelated text. Limit its
    # verification cost until we have more evidence of a repeated span.
    var size = min(count - start, limit)
    if best < 4:
        size = min(size, short_limit)
    for i in range(size):
        output.unsafe_store(i, history.unsafe_load(start + i))
    return size
