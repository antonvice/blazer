"""Four-position MTP. One target input followed by three tentative tokens."""
from max.gpu import global_idx
from max.gpu.host import DeviceContext
from max.gpu.primitives import warp
from ffn_lane import Floats, V, swiglu
from ffn_pack import Bytes
from m4_verify import blocks, rows, Out, dot
from q6_air import project


@always_inline
def feed_forward[tile: Int](gate: Bytes, up: Bytes, x: Floats, y: Out):
    # One warp handles one or two FFN rows. All four positions consume each
    # packed block before the lane advances. No intermediate tensors.
    var lane = global_idx.x & 31
    var row = (global_idx.x >> 5) * tile
    var pair = (lane >> 2) & 3
    var col = (lane & 3) * 8
    var g = V(0)
    var u = V(0)
    var g2 = V(0)
    var u2 = V(0)
    var unused = V(0)
    for i in range(lane >> 4, blocks, 2):
        var v = x.unsafe_offset(i * 256 + pair * 64 + col)
        var start = (row * blocks + i) * 144
        dot[9](gate.unsafe_offset(start), v, pair, col, g, unused)
        dot[9](up.unsafe_offset(start), v, pair, col, u, unused)
        comptime if tile == 2:
            var next = start + blocks * 144
            dot[9](gate.unsafe_offset(next), v, pair, col, g2, unused)
            dot[9](up.unsafe_offset(next), v, pair, col, u2, unused)
    comptime for t in range(4):
        var a = warp.sum(g[t])
        var b = warp.sum(u[t])
        if lane == 0:
            y.unsafe_store(t * rows + row, swiglu(a, b))
        comptime if tile == 2:
            var c = warp.sum(g2[t])
            var d = warp.sum(u2[t])
            if lane == 0:
                y.unsafe_store(t * rows + row + 1, swiglu(c, d))


def ffn1(g: Bytes, u: Bytes, x: Floats, y: Out):
    feed_forward[1](g, u, x, y)


def ffn2(g: Bytes, u: Bytes, x: Floats, y: Out):
    feed_forward[2](g, u, x, y)


def head1(w: Bytes, x: Floats, y: Out):
    project[4, 1, 4](w, x, y)


def head2(w: Bytes, x: Floats, y: Out):
    project[4, 2, 4](w, x, y)


def head4(w: Bytes, x: Floats, y: Out):
    project[4, 4, 4](w, x, y)


def narrow2(w: Bytes, x: Floats, y: Out):
    project[4, 2, 2](w, x, y)


def scale2(w: Bytes, x: Floats, y: Out):
    project[4, 2, 4, True](w, x, y)


def scale4(w: Bytes, x: Floats, y: Out):
    project[4, 4, 4, True](w, x, y)


def main() raises:
    var ctx = DeviceContext()
    _ = ctx.compile_function[ffn1]()
    _ = ctx.compile_function[ffn2]()
    _ = ctx.compile_function[head1]()
    _ = ctx.compile_function[head2]()
    _ = ctx.compile_function[head4]()
    _ = ctx.compile_function[narrow2]()
    _ = ctx.compile_function[scale2]()
    _ = ctx.compile_function[scale4]()
