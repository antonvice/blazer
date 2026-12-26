"""Qwen hybrid decoder block. The backend supplies graph nodes and tensor storage."""
from std.ffi import external_call
from cache_net import expert_logit, prefix_logit

# These handles are opaque tensor pointers. The temporary builder lives only
# during graph construction; neither tensor storage nor device memory crosses it.
def node[op: Int32](builder: UInt, x: UInt, y: UInt = 0) -> UInt:
    return external_call["lab_build_node", UInt](builder, op, x, y)


@export("lab_qwen_block")
def qwen_block(builder: UInt, x: UInt, recurrent: Int32, crop: Int32) abi("C") -> UInt:
    var norm = node[0](builder, x)  # attention RMSNorm
    var attn: UInt
    if recurrent:
        attn = node[1](builder, norm)  # Gated DeltaNet
    else:
        attn = node[2](builder, norm)  # gated grouped-query attention
    var skip = x
    if crop:
        attn = node[3](builder, attn)
        skip = node[3](builder, skip)
    var residual = node[4](builder, attn, skip)
    var post_norm = node[5](builder, residual)
    var mlp = node[6](builder, post_norm)  # dense or routed and shared experts
    return node[7](builder, mlp, residual)


@export("lab_mtp_projection")
def mtp_projection(builder: UInt, ctx: UInt, token_embedding: UInt, hidden: UInt) abi("C") -> UInt:
    """Build the NextN input from the verified hidden state and next-token embedding."""
    var h_norm = node[0](builder, hidden)
    var e_norm = node[1](builder, token_embedding)
    var joined = external_call["ggml_concat", UInt](ctx, e_norm, h_norm, Int32(0))
    return node[2](builder, joined)


@export("lab_silu_gate")
def silu_gate(ctx: UInt, normalized: UInt, gate: UInt) abi("C") -> UInt:
    """A shared graph expression; the selected backend can fuse the two operations."""
    var activated = external_call["ggml_silu", UInt](ctx, gate)
    return external_call["ggml_mul", UInt](ctx, normalized, activated)


@export("lab_dense_swiglu")
def dense_swiglu(builder: UInt, ctx: UInt, x: UInt) abi("C") -> UInt:
    """Bias-free dense feed-forward block shared by Qwen, its MTP head and Llama."""
    var up = node[0](builder, x)
    var gate = node[1](builder, x)
    var activated = external_call["ggml_swiglu_split", UInt](ctx, gate, up)
    return node[2](builder, activated)


@export("blazer_predict")
def predict(freq: Pointer[Float32, ImmUntrackedOrigin], last: Pointer[Int64, ImmUntrackedOrigin],
            slots: Pointer[Int32, ImmUntrackedOrigin], capacity: Int32, clock: Int64, count: Int32,
            current: Pointer[Int32, ImmUntrackedOrigin], width: Int32,
            history: Pointer[Int32, ImmUntrackedOrigin], rows: Int32, adaptive: Int32,
            scores: Pointer[Float32, MutUntrackedOrigin], limit: Int32, result: Pointer[Int32, MutUntrackedOrigin]) abi("C") -> Int32:
    """Vote for missing experts from similar verified routes in this layer."""
    var total = 0
    var best = 0
    var k = Int(width)
    for row in range(Int(rows)):
        var base = 2 * row * k
        var matches = 0
        for i in range(k):
            for j in range(k):
                if current.unsafe_load(i) == history.unsafe_load(base + j):
                    matches += 1
                    break
        if matches < 2 or matches * 3 < k:
            continue
        best = max(best, matches)
        var weight = matches * matches * matches
        total += weight
        for j in range(k):
            var id = Int(history.unsafe_load(base + k + j))
            scores.unsafe_store(id, scores.unsafe_load(id) + Float32(weight))
    # Adaptive reads require a strong match and agreement across neighbors.
    if adaptive and best * 8 < k * 5:
        return 0
    var n = 0
    for e in range(Int(count)):
        var seen = last.unsafe_load(e)
        if seen < 0 or slots.unsafe_load(e) < capacity:
            continue
        if adaptive and scores.unsafe_load(e) * 4 < Float32(3 * total):
            continue
        var score = scores.unsafe_load(e) + freq.unsafe_load(e) / Float32(1 + clock - seen)
        scores.unsafe_store(e, score)
        var j = n
        while j > 0:
            var i = Int(result.unsafe_load(j - 1))
            if score <= scores.unsafe_load(i):
                break
            if j < Int(limit):
                result.unsafe_store(j, Int32(i))
            j -= 1
        if j < Int(limit):
            result.unsafe_store(j, Int32(e))
            n = min(n + 1, Int(limit))
    return Int32(n)


@export("blazer_victim")
def victim(head: Pointer[Int32, ImmUntrackedOrigin], link: Pointer[Int32, ImmUntrackedOrigin],
           keys: Pointer[Int32, ImmUntrackedOrigin], seen: Pointer[UInt32, ImmUntrackedOrigin],
           last: Pointer[Int64, ImmUntrackedOrigin], clock: Pointer[Int64, ImmUntrackedOrigin],
           width: Int32, layer: Int32, generation: UInt32, classes: Int32, bonus: Int64) abi("C") -> Int32:
    """Rank the oldest unselected resident in each frequency class."""
    var result = Int32(-1)
    var worst = Int64(-1)
    for rank in range(Int(classes)):
        var slot = head.unsafe_load(rank)
        while slot >= 0:
            var key = keys.unsafe_load(Int(slot))
            if key < 0:
                return slot
            var owner = key // width
            if owner == layer and seen.unsafe_load(Int(key % width)) == generation:
                slot = link.unsafe_load(Int(slot))
                continue
            var age = clock.unsafe_load(Int(owner)) - last.unsafe_load(Int(key))
            # Give recent one-off prompt hits less protection than repeated hits.
            var score = (age + bonus) << Int64(Int(classes) - 1 - rank)
            if score > worst:
                result = slot
                worst = score
            break
    return result


@export("blazer_prompt_scores")
def prompt_scores(ids: Pointer[Int32, ImmUntrackedOrigin], n: Int32, width: Int32, count: Int32,
                  ema: Pointer[Float32, MutUntrackedOrigin], priority: Pointer[Float32, MutUntrackedOrigin],
                  credit: Pointer[Float32, MutUntrackedOrigin], learned: Int32) abi("C"):
    """Fuse the route histogram and learned score. No hidden-layer allocations."""
    var length = Int(n) * Int(width)
    var tail = min(Int(n), 8) * Int(width)
    for e in range(Int(count)):
        credit.unsafe_store(e, 0)
        priority.unsafe_store(e, 0)
    for i in range(length):
        var e = Int(ids.unsafe_load(i))
        if e < 0 or e >= Int(count):
            continue  # The caller's plan validates the IDs before use.
        credit.unsafe_store(e, credit.unsafe_load(e) + 1)
        if i >= length - tail:
            priority.unsafe_store(e, priority.unsafe_load(e) + 1)
    for e in range(Int(count)):
        var hits = credit.unsafe_load(e)
        var recent = priority.unsafe_load(e)
        var rate = hits / (hits + Float32(length) / Float32(count))
        var end_rate = recent / (recent + Float32(tail) / Float32(count))
        var past = ema.unsafe_load(e)
        var score = rate
        if learned:
            score = expert_logit(rate, end_rate, past, Float32(1 if hits > 0 else 0))
            # Convert confidence to the host cache's eight log-frequency classes.
            var rank = max(0, min(7, Int(score + 3)))
            credit.unsafe_store(e, Float32(1 << rank))
        priority.unsafe_store(e, score)
        ema.unsafe_store(e, past * 0.75 + rate * 0.25)


@export("blazer_prefix_logit")
def prefix_score(age: Int32, near: Int32, total: Int32, prior: Int32) abi("C") -> Float32:
    """Rank cache entries only. The server still checks tokens and LoRA identity."""
    var repeat: Float32 = 0
    if prior:
        repeat = 1 / Float32(prior)
    return prefix_logit(1 / Float32(age), Float32(near) / 8, Float32(total) / 32, repeat)


@export("blazer_bank_count")
def bank_count(layers: Int32, experts: Int32, resident: UInt64, routed: UInt64) abi("C") -> Int32:
    """Balance Metal banks without stranding a group too small to hold one routed layer."""
    if routed == 0 or experts <= 0:
        return 1
    var fill = Float64(min(resident, routed)) / Float64(routed)
    for groups in range(1, Int(layers) + 1):
        var small = Int(layers) // groups
        var large = (Int(layers) + groups - 1) // groups
        # The grouped Metal matmul accepts at most 1024 slots, including the spare.
        if Float64(large * Int(experts)) * fill <= 1024 and Float64(small * Int(experts)) * fill >= Float64(experts + 1):
            return Int32(groups)
    return 1


@export("blazer_time_scores")
def time_scores(ids: Pointer[Int32, ImmUntrackedOrigin], width: Int32, count: Int32, step: Int32,
                layer: Int32, depth: Int32, last: Pointer[Int32, MutUntrackedOrigin],
                gaps: Pointer[Float32, MutUntrackedOrigin], value: Pointer[Float32, MutUntrackedOrigin]) abi("C"):
    """Estimate milliseconds saved at the next reuse within 16 decode steps."""
    from time_net import benefit
    var peer: Float32 = 0
    for j in range(Int(width)):
        var e = Int(ids.unsafe_load(j))
        if e < 0 or e >= Int(count):
            continue  # Let the normal slot planner reject invalid routes.
        var prev = last.unsafe_load(e)
        var gap: Float32 = 0
        if prev:
            gap = 8 / Float32(8 + step - prev)
        var v = gaps.unsafe_load[width=4](4*e)
        gaps.unsafe_store[width=4](4*e, SIMD[DType.float32, 4](v[1], v[2], v[3], gap))
        last.unsafe_store(e, step)
        peer += gap
    peer /= Float32(width)
    for j in range(Int(width)):
        var e = Int(ids.unsafe_load(j))
        if e >= 0 and e < Int(count):
            var rank = 1 - Float32(j) / Float32(width)
            value.unsafe_store(e, benefit(gaps.unsafe_load[width=4](4*e), rank, Float32(layer+1)/Float32(depth), peer))
