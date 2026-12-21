"""Marginal cost of extending a greedy MTP draft, in microseconds."""


@export("lab_mtp_margin")
def margin(
    prefix: Float32, expected: Float32, hits: Int32, attempts: Int32,
    draft_us: Float32, verify_us: Float32, longer_us: Float32, width: Int32,
) abi("C") -> Float32:
    # The next candidate is unknown. Estimate conditional acceptance from
    # verified prefixes, with a two-of-three prior until evidence arrives.
    var continuation = (Float32(hits) + 2) / (Float32(attempts) + 3)
    var extra_tokens = prefix * continuation
    var cost_per_token = (verify_us + Float32(width) * draft_us) / expected
    # No credit for negative increments caused by timing noise. Bound the
    # penalty so a single slow verification cannot prevent future exploration.
    var extra_verify = min(max(longer_us - verify_us, Float32(0)), draft_us)
    return extra_tokens * cost_per_token - draft_us - extra_verify
