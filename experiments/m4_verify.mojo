"""One decode position or a group of verification positions from GGUF Q4_K bytes."""
from max.gpu import global_idx
from max.gpu.host import DeviceContext
from max.gpu.primitives import warp
from std.ffi import external_call
from std.sys import argv
from std.time import perf_counter_ns
from ffn_lane import Floats, V, swiglu
from ffn_pack import Bytes

comptime Out = Pointer[Float32, MutUntrackedOrigin]
comptime width = 2560
comptime rows = 9216
comptime blocks = width // 256


# 1: separate tokens. 2: share packed bytes. 3: share decoded values.
# 4: also keep eight partial sums across blocks and reduce once per lane.
# 5: tile two rows. 6: fold the high nibble shift into the scale. 7: both.
# 8: the same tile and scale for ordinary single-position decode.
# 9: four positions share each unpack and keep four scalar sums in acc0.
def dot[mode: Int](w: Bytes, x: Floats, pair: Int, col: Int, mut acc0: V, mut acc1: V):
    # Each 144-byte block encodes four groups of 64. A group's two
    # six-bit scales and minima share the 12 bytes after the two halves.
    var d = w.unsafe_bitcast[Float16]().unsafe_load[width=2]().cast[DType.float32]()
    var k = (pair & 1) * 2
    var s = w.unsafe_load[width=2](4 + k)
    var m = w.unsafe_load[width=2](8 + k)
    var h = w.unsafe_load[width=2](12 + k)
    var scale = (s & 63) if pair < 2 else ((h & 15) | ((s >> 6) << 4))
    var minimum = (m & 63) if pair < 2 else ((h >> 4) | ((m >> 6) << 4))
    var a = scale.cast[DType.float32]() * d[0]
    var b = minimum.cast[DType.float32]() * d[1]
    var q = w.unsafe_load[width=8](16 + pair * 32 + col)
    var lo = (q & 15).cast[DType.float32]()
    var hi = (q >> 4).cast[DType.float32]()
    comptime if mode >= 6:
        hi = (q & 240).cast[DType.float32]()
        a[1] *= 0.0625
    comptime if mode >= 3:
        lo = lo * a[0] - b[0]
        hi = hi * a[1] - b[1]
    comptime for t in range(4 if mode == 9 else (1 if mode == 1 or mode == 8 else 2)):
        var u = x.unsafe_load[width=8](t * width)
        var v = x.unsafe_load[width=8](t * width + 32)
        var term = V(0)
        comptime if mode == 4:
            term = u * lo + v * hi
        elif mode >= 3:
            term[0] = (u * lo + v * hi).reduce_add()
        else:
            term[0] = (u * lo).reduce_add() * a[0] + (v * hi).reduce_add() * a[1] - (
                u.reduce_add() * b[0] + v.reduce_add() * b[1]
            )
        comptime if mode == 9:
            acc0[t] += term[0]
        elif t == 0:
            acc0 += term
        else:
            acc1 += term


def verify[mode: Int](gate: Bytes, up: Bytes, x: Floats, y: Out):
    # Each warp consumes two 256-weight blocks per iteration.
    var lane = global_idx.x & 31
    var row = global_idx.x >> 5
    comptime tile = mode == 5 or mode >= 7
    comptime if tile:
        row *= 2
    var first = 0
    comptime if mode == 1:
        first = row & 1
        row = row >> 1
    var pair = (lane >> 2) & 3
    var col = (lane & 3) * 8
    var g0 = V(0)
    var g1 = V(0)
    var u0 = V(0)
    var u1 = V(0)
    var g2 = V(0)
    var g3 = V(0)
    var u2 = V(0)
    var u3 = V(0)
    for i in range(lane >> 4, blocks, 2):
        var v = x.unsafe_offset(first * width + i * 256 + pair * 64 + col)
        var start = (row * blocks + i) * 144
        dot[mode](gate.unsafe_offset(start), v, pair, col, g0, g1)
        dot[mode](up.unsafe_offset(start), v, pair, col, u0, u1)
        comptime if tile:
            var second = start + blocks * 144
            dot[mode](gate.unsafe_offset(second), v, pair, col, g2, g3)
            dot[mode](up.unsafe_offset(second), v, pair, col, u2, u3)
    comptime for t in range(1 if mode == 1 or mode == 8 else 2):
        var g = g0 if t == 0 else g1
        var u = u0 if t == 0 else u1
        var gate_sum = warp.sum(g.reduce_add() if mode == 4 else g[0])
        var up_sum = warp.sum(u.reduce_add() if mode == 4 else u[0])
        if lane == 0:
            y.unsafe_store((first + t) * rows + row, swiglu(gate_sum, up_sum))
        comptime if tile:
            var g_next = warp.sum(g2[0] if t == 0 else g3[0])
            var u_next = warp.sum(u2[0] if t == 0 else u3[0])
            if lane == 0:
                y.unsafe_store(t * rows + row + 1, swiglu(g_next, u_next))


def compare[tiled: Bool](path: String) raises:
    var gate = open(path + "/gate.q4k", "r").read_bytes()
    var up = open(path + "/up.q4k", "r").read_bytes()
    var x = open(path + "/input.f32", "r").read_bytes()
    var reference = open(path + "/swiglu.f32", "r").read_bytes()
    if len(gate) != rows * blocks * 144 or len(up) != len(gate) or len(x) != width * 8 or len(reference) != rows * 8:
        raise Error("expected two 2560-wide Q4_K activation vectors and 9216 outputs each")
    var ctx = DeviceContext()
    var dg = ctx.enqueue_create_buffer[DType.uint8](len(gate))
    var du = ctx.enqueue_create_buffer[DType.uint8](len(up))
    var dx = ctx.enqueue_create_buffer[DType.float32](width * 2)
    var dy = ctx.enqueue_create_buffer[DType.float32](rows * 2)
    ctx.enqueue_copy(dg, gate.unsafe_ptr())
    ctx.enqueue_copy(du, up.unsafe_ptr())
    ctx.enqueue_copy(dx, x.unsafe_ptr().unsafe_bitcast[Float32]())
    ctx.synchronize()
    _ = gate^
    _ = up^
    _ = x^
    var first = ctx.compile_function[verify[5 if tiled else 1]]()
    var second = ctx.compile_function[verify[6 if tiled else 2]]()
    var decoded = ctx.compile_function[verify[3]]()
    var fourth = ctx.compile_function[verify[7 if tiled else 4]]()
    var y = List[Float32](length=rows * 2, fill=0)
    for r in range(-20, 40):
        for j in range(10):
            # Balance position and immediate predecessor over every ten sets.
            var shift = (j + 1) // 2 if j % 2 else -(j // 2)
            var k = (r + 20 + shift + 10) % 10
            var op = k % 5
            var n = 1 if k < 5 else 8
            var start = perf_counter_ns()
            for _i in range(n):
                if op == 0:
                    if not external_call["stock_enqueue", Int32]():
                        raise Error("could not submit stock graph")
                elif op == 1:
                    ctx.enqueue_function(first, dg, du, dx, dy, grid_dim=rows // (8 if tiled else 2), block_dim=128)
                elif op == 2:
                    ctx.enqueue_function(second, dg, du, dx, dy, grid_dim=rows // 4, block_dim=128)
                elif op == 3:
                    ctx.enqueue_function(decoded, dg, du, dx, dy, grid_dim=rows // 4, block_dim=128)
                else:
                    ctx.enqueue_function(fourth, dg, du, dx, dy, grid_dim=rows // (8 if tiled else 4), block_dim=128)
            if op == 0:
                external_call["stock_wait", NoneType]()
            else:
                ctx.synchronize()
            var elapsed = Int(perf_counter_ns() - start)
            if r >= 0:
                print(r, op, n, elapsed)
            elif r == -1 and op != 0 and n == 1:
                ctx.enqueue_copy(y.unsafe_ptr(), dy)
                ctx.synchronize()
                for t in range(2):
                    var norm = Float64(0)
                    var diff = Float64(0)
                    var peak = Float64(0)
                    for i in range(t * rows, (t + 1) * rows):
                        var gold = Float64(reference.unsafe_ptr().unsafe_bitcast[Float32]().unsafe_load(i))
                        var err = Float64(y[i]) - gold
                        norm += gold * gold
                        diff += err * err
                        peak = max(peak, abs(err))
                    print("check", op, t, peak, (diff / norm) ** 0.5)
                    if not (norm > 0 and diff <= 1e-8 * norm and peak < 1e-5):
                        raise Error("Mojo disagrees with captured Metal output")


def main() raises:
    if len(argv()) != 2 and not (len(argv()) == 3 and argv()[2] == "--tile"):
        raise Error("expected two-token capture path")
    try:
        if not external_call["stock_init_pair", Int32]((argv()[1] + "\0").unsafe_ptr()):
            raise Error("stock must exactly reproduce both captured positions")
        if len(argv()) == 3:
            compare[True](argv()[1])
        else:
            compare[False](argv()[1])
    finally:
        external_call["stock_free", NoneType]()
