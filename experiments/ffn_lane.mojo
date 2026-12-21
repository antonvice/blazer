"""One 32-lane SIMD group computes one packed gate/up pair and SwiGLU."""
from std.math import exp
from std.sys import argv
from ffn_pack import Bytes, pack

comptime Floats = Pointer[Float32, ImmUntrackedOrigin]
comptime V = SIMD[DType.float32, 8]
comptime Pair = SIMD[DType.float32, 2]


def projection(w: Bytes, offset: Int, lo: V, hi: V, sums: Pair) -> Float32:
    var d = (
        w.unsafe_bitcast[Float16]().unsafe_load[width=2]().cast[DType.float32]()
    )
    var scales = w.unsafe_load[width=4](4).cast[DType.float32]()
    var q = w.unsafe_load[width=8](8 + offset)
    var x0 = (lo * (q & 15).cast[DType.float32]()).reduce_add()
    var x1 = (hi * (q >> 4).cast[DType.float32]()).reduce_add()
    return d[0] * (x0 * scales[0] + x1 * scales[1]) - d[1] * (
        sums[0] * scales[2] + sums[1] * scales[3]
    )


def partial(
    gate: Bytes, up: Bytes, x: Floats, row: Int, lane: Int, groups: Int
) -> Pair:
    var acc = Pair(0)
    var offset = 8 * (lane & 3)
    for i in range(lane >> 2, groups, 8):
        var lo = x.unsafe_load[width=8](i * 64 + offset)
        var hi = x.unsafe_load[width=8](i * 64 + offset + 32)
        var sums = Pair(lo.reduce_add(), hi.reduce_add())
        var pos = (row * groups + i) * 40
        acc[0] += projection(gate.unsafe_offset(pos), offset, lo, hi, sums)
        acc[1] += projection(up.unsafe_offset(pos), offset, lo, hi, sums)
    return acc


def swiglu(gate: Float32, up: Float32) -> Float32:
    return gate * up / (1 + exp(-gate))


def weights(path: String, blocks: Int) raises -> List[UInt8]:
    var raw = open(path, "r").read_bytes()
    if len(raw) != 144 * blocks:
        raise Error("Q4_K size mismatch")
    var dst = List[UInt8](length=blocks * 160, fill=0)
    pack(
        raw.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
        dst.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
        blocks,
    )
    _ = raw^
    return dst^


def validate[
    run: def(
        Bytes, Bytes, Floats, Pointer[Float32, MutUntrackedOrigin], Int, Int
    ) raises thin -> None
]() raises:
    if len(argv()) != 2:
        raise Error("Expected the Metal capture directory")
    var dir = argv()[1] + "/"
    var x = open(dir + "input.f32", "r").read_bytes()
    var reference = open(dir + "swiglu.f32", "r").read_bytes()
    if not len(x) or len(x) % 1024 or not len(reference) or len(reference) % 16:
        raise Error(
            "Expected full Q4_K blocks and a multiple of four output rows"
        )
    var groups = len(x) // 256
    var rows = len(reference) // 4
    var gate = weights(dir + "gate.q4k", rows * groups // 4)
    var up = weights(dir + "up.q4k", rows * groups // 4)
    var y = List[Float32](length=rows, fill=0)
    run(
        gate.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
        up.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
        x.unsafe_ptr()
        .unsafe_bitcast[Float32]()
        .unsafe_origin_cast[MutUntrackedOrigin](),
        y.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
        rows,
        groups,
    )
    # Keep the owners live across the calls taking untracked pointers.
    _ = x^
    _ = gate^
    _ = up^
    var peak = Float64(0)
    var norm = Float64(0)
    var diff = Float64(0)
    for row in range(rows):
        var expected = Float64(
            reference.unsafe_ptr().unsafe_bitcast[Float32]().unsafe_load(row)
        )
        var delta = Float64(y[row]) - expected
        peak = max(peak, abs(delta))
        norm += expected * expected
        diff += delta * delta
    if not (norm > 0 and diff <= 1e-8 * norm):
        raise Error("relative L2 exceeds 0.0001")
    print(rows, peak, (diff / norm) ** 0.5)


def simulate(
    gate: Bytes,
    up: Bytes,
    x: Floats,
    output: Pointer[Float32, MutUntrackedOrigin],
    rows: Int,
    groups: Int,
) raises:
    for row in range(rows):
        var acc = Pair(0)
        for lane in range(32):
            acc += partial(gate, up, x, row, lane, groups)
        output.unsafe_store(row, swiglu(acc[0], acc[1]))


def main() raises:
    validate[simulate]()
