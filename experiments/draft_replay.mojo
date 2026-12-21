"""Time the exact native Mojo object on one recorded greedy token sequence."""
from std.benchmark import Bencher
from std.ffi import external_call
from std.sys import argv
from std.time import perf_counter_ns


def replay(ids: List[Int32], prefix: Int) -> Tuple[Int, Int, Int]:
    var output = Array[Int32, 16](fill=0)
    var pos = prefix
    var calls = 0
    var proposed = 0
    var accepted = 0
    # The sampled token is outside the history. The last ID is the stop token.
    while pos < len(ids) - 1:
        var n = external_call["lab_draft", Int](
            ids.unsafe_ptr(), pos, ids[pos], Int(3), Int(16), Pointer(to=output[0])
        )
        calls += 1
        proposed += n
        pos += 1
        for i in range(n):
            if pos == len(ids) - 1:
                break  # The server excludes the terminal ID from accepted drafts.
            if output[i] != ids[pos]:
                # The hybrid backend replays the accepted prefix plus its
                # correction, then samples one more token before the next lookup.
                pos += 1
                break
            accepted += 1
            pos += 1
    return (calls, proposed, accepted)


def main() raises:
    var args = argv()
    if len(args) < 7:
        raise Error("Expected task, prefix length, proposals, accepted and token IDs")
    var prefix = Int(args[2])
    var ids = List[Int32]()
    for i in range(5, len(args)):
        ids.append(Int32(Int(args[i])))
    if prefix <= 0 or prefix >= len(ids):
        raise Error("Invalid prompt length")
    var (calls, proposed, accepted) = replay(ids, prefix)
    if proposed != Int(args[3]) or accepted != Int(args[4]):
        raise Error("Replay differs from server: ", proposed, " proposed, ", accepted, " accepted")

    def iteration() {imm}:
        _ = replay(ids, prefix)

    var warmup = Bencher(500)
    warmup.iter(iteration)
    comptime samples = 20000
    var bench = Bencher(samples)
    var start = perf_counter_ns()
    bench.iter(iteration)
    var elapsed = perf_counter_ns() - start
    print(args[1], calls, proposed, accepted, Float64(bench.elapsed) / samples,
          Float64(elapsed) / samples)
