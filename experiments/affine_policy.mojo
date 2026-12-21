"""Greedy speculation policy. Observe real committed tokens, never replay work."""
from std.ffi import external_call


@export("lab_mtp_decision")
def decision(
    a: Int64, b: Int64, c: Int64, elapsed: Int64, passes: Int32,
    hits: Int32, warning: Int32,
) abi("C") -> Int32:
    # Three ordinary target steps give a local price for one token. Ignore
    # a single noisy eight-pass window unless even draft acceptance is poor.
    if passes < 8 or elapsed <= 0 or min(a, min(b, c)) <= 0:
        return 0
    var single = a + b + c - min(a, min(b, c)) - max(a, max(b, c))
    if not external_call["lab_shutdown", Int32](single, elapsed, passes, hits):
        return 0
    if warning or hits * 4 <= passes:
        return 2
    return 1
