"""Trial only. Reuse the native search and let the model verify every guess."""
from draft import Tokens, Draft, propose


@export("lab_bounded")
def bounded(history: Tokens, count: Int, sampled: Int32, minimum: Int, limit: Int,
            output: Draft, eos: Int32, eot: Int32, newline: Int32) abi("C") -> Int:
    var n = propose[12](history, count, sampled, minimum, limit, output)
    if not n:
        return 0
    # A long uninterrupted line often represents a single copied field.
    var one_line = count >= 32 and sampled != newline
    if one_line:
        for i in range(count - 32, count):
            if history.unsafe_load(i) == newline:
                one_line = False
                break
    for i in range(n):
        var token = output.unsafe_load(i)
        if token == eos or token == eot or (one_line and token == newline):
            return i
    return n
