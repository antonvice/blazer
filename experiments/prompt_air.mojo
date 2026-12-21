"""Single-sequence Qwen3.5 prompt operators for the M4 Metal encoder."""
from max.gpu import global_idx
from max.gpu.host import DeviceContext
from max.gpu.primitives import warp
from std.math import exp

comptime Read = Pointer[Float32, ImmUntrackedOrigin]
comptime Write = Pointer[Float32, MutUntrackedOrigin]
comptime Count = Pointer[Int32, ImmUntrackedOrigin]
comptime Vec = SIMD[DType.float32, 4]


@always_inline
def dot(a: Vec, b: Vec) -> Float32:
    var v = Float32(0)
    comptime for j in range(4):
        v += a[j] * b[j]
    return warp.sum(v)


@always_inline
def delta[rows: Int](
    q: Read, k: Read, v: Read, g: Read, beta: Read, state: Read,
    pk: Read, pv: Read, pgb: Read, pending: Count,
    dst: Write, final_state: Write, length: Int32, stride_v: Int32, capacity: Int32,
):
    # A group keeps adjacent rows of one head live across the entire prompt.
    var lane = global_idx.x & 31
    var base = (global_idx.x >> 5) * rows
    var head = base >> 7
    var kc = (head & 15) * 128 + lane * 4
    var sc = base * 128 + lane * 4
    var s = SIMD[DType.float32, rows * 4](0)
    comptime for r in range(rows):
        var x = state.unsafe_load[width=4](sc + r * 128)
        comptime for j in range(4):
            s[4 * r + j] = x[j]

    # Replay the cached inputs left by speculation before consuming new rows.
    # The host leaves small verification batches and snapshots to stock.
    if capacity > 0:
        for t in range(Int(pending.unsafe_load(0))):
            var key = pk.unsafe_load[width=4](t * 2048 + kc)
            var decay = exp(pgb.unsafe_load(t * 32 + head))
            var b = pgb.unsafe_load((Int(capacity) + t) * 32 + head)
            comptime for r in range(rows):
                var h = Vec(0)
                comptime for j in range(4):
                    h[j] = s[4 * r + j] * decay
                var diff = pv.unsafe_load(t * 4096 + base + r) - dot(h, key)
                h += key * (diff * b)
                comptime for j in range(4):
                    s[4 * r + j] = h[j]

    for t in range(Int(length)):
        var key = k.unsafe_load[width=4](t * 2048 + kc)
        var query = q.unsafe_load[width=4](t * 2048 + kc)
        var decay = exp(g.unsafe_load(t * 32 + head))
        var b = beta.unsafe_load(t * 32 + head)
        comptime for r in range(rows):
            var h = Vec(0)
            comptime for j in range(4):
                h[j] = s[4 * r + j] * decay
            var diff = v.unsafe_load(t * Int(stride_v) + base + r) - dot(h, key)
            h += key * (diff * b)
            comptime for j in range(4):
                s[4 * r + j] = h[j]
            var score = dot(h, query)
            if lane == 0:
                dst.unsafe_store(t * 4096 + base + r, score * Float32(0.08838834764831845))
    comptime for r in range(rows):
        var h = Vec(0)
        comptime for j in range(4):
            h[j] = s[4 * r + j]
        final_state.unsafe_store(sc + r * 128, h)


def activate[width: Int](gate: Read, up: Read, dst: Write):
    var offset = global_idx.x * width
    var a = gate.unsafe_load[width=width](offset)
    var b = up.unsafe_load[width=width](offset)
    dst.unsafe_store(offset, (a / (1 + exp(-a))) * b)


def one(
    q: Read, k: Read, v: Read, g: Read, b: Read, s: Read,
    pk: Read, pv: Read, pgb: Read, rep: Count, dst: Write, cache: Write,
    n: Int32, step: Int32, cap: Int32,
):
    delta[1](q, k, v, g, b, s, pk, pv, pgb, rep, dst, cache, n, step, cap)


def two(
    q: Read, k: Read, v: Read, g: Read, b: Read, s: Read,
    pk: Read, pv: Read, pgb: Read, rep: Count, dst: Write, cache: Write,
    n: Int32, step: Int32, cap: Int32,
):
    delta[2](q, k, v, g, b, s, pk, pv, pgb, rep, dst, cache, n, step, cap)


def four(
    q: Read, k: Read, v: Read, g: Read, b: Read, s: Read,
    pk: Read, pv: Read, pgb: Read, rep: Count, dst: Write, cache: Write,
    n: Int32, step: Int32, cap: Int32,
):
    delta[4](q, k, v, g, b, s, pk, pv, pgb, rep, dst, cache, n, step, cap)


def act4(gate: Read, up: Read, dst: Write):
    activate[4](gate, up, dst)


def act8(gate: Read, up: Read, dst: Write):
    activate[8](gate, up, dst)


def expand(
    weights: Pointer[UInt8, ImmUntrackedOrigin],
    dst: Pointer[Float16, MutUntrackedOrigin],
):
    # Eight lanes unpack one 144-byte Q4_K block to the half precision values
    # used by the M4 matrix kernel. This runs once per resident matrix.
    var i = global_idx.x
    var block = i >> 3
    var pair = (i >> 1) & 3
    var col = (i & 1) * 16
    var w = weights.unsafe_offset(block * 144)
    var dm = w.unsafe_bitcast[Float16]().unsafe_load[width=2]().cast[DType.float32]()
    var k = (pair & 1) * 2
    var s = w.unsafe_load[width=2](4 + k)
    var m = w.unsafe_load[width=2](8 + k)
    var h = w.unsafe_load[width=2](12 + k)
    var scales = (s & 63) if pair < 2 else ((h & 15) | ((s >> 6) << 4))
    var mins = (m & 63) if pair < 2 else ((h >> 4) | ((m >> 6) << 4))
    var a = scales.cast[DType.float32]() * dm[0]
    var b = mins.cast[DType.float32]() * dm[1]
    var pos = block * 256 + pair * 64 + col
    comptime for j in range(2):
        var q = w.unsafe_load[width=8](16 + pair * 32 + col + j * 8)
        var lo = (q & 15).cast[DType.float32]() * a[0] - b[0]
        var hi = (q >> 4).cast[DType.float32]() * a[1] - b[1]
        dst.unsafe_store(pos + j * 8, lo.cast[DType.float16]())
        dst.unsafe_store(pos + 32 + j * 8, hi.cast[DType.float16]())


def main() raises:
    var ctx = DeviceContext()
    _ = ctx.compile_function[one]()
    _ = ctx.compile_function[two]()
    _ = ctx.compile_function[four]()
    _ = ctx.compile_function[act4]()
    _ = ctx.compile_function[act8]()
    _ = ctx.compile_function[expand]()
