"""Alternate stock, a Mojo warp per row and a warp sharing inputs across two rows."""
from max.gpu import global_idx
from max.gpu.host import DeviceContext
from max.gpu.primitives import warp
from std.ffi import external_call
from std.sys import argv
from std.time import perf_counter_ns
from ffn_gpu import fused
from ffn_lane import Floats, Pair, projection, swiglu, validate
from ffn_pack import Bytes


def two_rows(
    gate: Bytes,
    up: Bytes,
    x: Floats,
    y: Pointer[Float32, MutUntrackedOrigin],
    groups: Int32,
):
    var tid = global_idx.x
    var row = (tid >> 5) * 2
    var lane = tid & 31
    var offset = 8 * (lane & 3)
    var acc = SIMD[DType.float32, 4](0)
    for i in range(lane >> 2, Int(groups), 8):
        var lo = x.unsafe_load[width=8](i * 64 + offset)
        var hi = x.unsafe_load[width=8](i * 64 + offset + 32)
        var sums = Pair(lo.reduce_add(), hi.reduce_add())
        comptime for k in range(2):
            var pos = ((row + k) * Int(groups) + i) * 40
            acc[2 * k] += projection(gate.unsafe_offset(pos), offset, lo, hi, sums)
            acc[2 * k + 1] += projection(up.unsafe_offset(pos), offset, lo, hi, sums)
    comptime for k in range(2):
        var g = warp.sum(acc[2 * k])
        var u = warp.sum(acc[2 * k + 1])
        if lane == 0:
            y.unsafe_store(row + k, swiglu(g, u))


def compare(
    gate: Bytes,
    up: Bytes,
    x: Floats,
    y: Pointer[Float32, MutUntrackedOrigin],
    rows: Int,
    groups: Int,
) raises:
    if rows % 8:
        raise Error("two rows per warp requires a multiple of eight rows")
    var ctx = DeviceContext()
    var dg = ctx.enqueue_create_buffer[DType.uint8](rows * groups * 40)
    var du = ctx.enqueue_create_buffer[DType.uint8](rows * groups * 40)
    var dx = ctx.enqueue_create_buffer[DType.float32](groups * 64)
    var dy = ctx.enqueue_create_buffer[DType.float32](rows)
    ctx.enqueue_copy(dg, gate)
    ctx.enqueue_copy(du, up)
    ctx.enqueue_copy(dx, x)
    ctx.synchronize()
    var baseline = List[Float32](length=rows, fill=0)
    var cached = ctx.compile_function[two_rows]()
    for iteration in range(-32, 96):
        var samples = List[Int](length=4, fill=0)
        # Rotate 0,1,3,2 to balance position and predecessor within each set.
        for j in range(4):
            var index = (iteration + 32 + (j ^ (j >> 1))) % 4
            var start = perf_counter_ns()
            if index == 0:
                if not external_call["stock_eval", Int32]():
                    raise Error("stock graph failed")
            elif index == 1:
                ctx.enqueue_function[fused](
                    dg, du, dx, dy, Int32(groups), grid_dim=rows // 4, block_dim=128
                )
                ctx.synchronize()
            elif index == 2:
                ctx.enqueue_function[two_rows](
                    dg, du, dx, dy, Int32(groups), grid_dim=rows // 8, block_dim=128
                )
                ctx.synchronize()
            else:
                ctx.enqueue_function(
                    cached, dg, du, dx, dy, Int32(groups), grid_dim=rows // 8, block_dim=128
                )
                ctx.synchronize()
            samples[index] = Int(perf_counter_ns() - start)
            if iteration == -2 and index == 1:
                ctx.enqueue_copy(baseline.unsafe_ptr(), dy)
                ctx.synchronize()
            if iteration == -1 and index >= 2:
                ctx.enqueue_copy(y, dy)
                ctx.synchronize()
                for i in range(rows):
                    if y.unsafe_load(i) != baseline[i]:
                        raise Error("two-row output changed")
        if iteration >= 0:
            print(samples)
    ctx.enqueue_copy(y, dy)
    ctx.synchronize()


def main() raises:
    if len(argv()) != 2:
        raise Error("expected a 4B capture directory")
    try:
        if not external_call["stock_init", Int32]((argv()[1] + "\0").unsafe_ptr()):
            raise Error("stock Metal output must reproduce the captured tensor")
        validate[compare]()
    finally:
        # Free resident buffers before ggml tears down the device.
        external_call["stock_free", NoneType]()
