"""Time a packed, fused single-token Q4_K gate/up/SwiGLU on a 32-lane GPU."""
from max.gpu import global_idx
from max.gpu.host import DeviceContext
from max.gpu.primitives import warp
from std.time import perf_counter_ns
from ffn_lane import Floats, partial, swiglu, validate
from ffn_pack import Bytes


def fused(
    gate: Bytes,
    up: Bytes,
    x: Floats,
    y: Pointer[Float32, MutUntrackedOrigin],
    groups: Int32,
):
    var tid = global_idx.x
    var row = tid >> 5
    var lane = tid & 31
    var acc = partial(gate, up, x, row, lane, Int(groups))
    var g = warp.sum(acc[0])
    var u = warp.sum(acc[1])
    if lane == 0:
        y.unsafe_store(row, swiglu(g, u))


def run_gpu(
    gate: Bytes,
    up: Bytes,
    x: Floats,
    y: Pointer[Float32, MutUntrackedOrigin],
    rows: Int,
    groups: Int,
) raises:
    var ctx = DeviceContext()
    var dg = ctx.enqueue_create_buffer[DType.uint8](rows * groups * 40)
    var du = ctx.enqueue_create_buffer[DType.uint8](rows * groups * 40)
    var dx = ctx.enqueue_create_buffer[DType.float32](groups * 64)
    var dy = ctx.enqueue_create_buffer[DType.float32](rows)
    ctx.enqueue_copy(dg, gate)
    ctx.enqueue_copy(du, up)
    ctx.enqueue_copy(dx, x)
    if rows % 8:
        raise Error("expected a multiple of eight rows")
    ctx.synchronize()
    # Rotate the order within each set. Skip compilation and clock ramp-up.
    var reference = List[Float32](length=rows, fill=0)
    for iteration in range(-32, 96):
        var samples = List[Int](length=4, fill=0)
        for j in range(4):
            var index = (iteration + j + 32) % 4
            var threads = 32 << index
            var start = perf_counter_ns()
            ctx.enqueue_function[fused](
                dg,
                du,
                dx,
                dy,
                Int32(groups),
                grid_dim=rows * 32 // threads,
                block_dim=threads,
            )
            ctx.synchronize()
            samples[index] = Int(perf_counter_ns() - start)
            if iteration == -1:
                ctx.enqueue_copy(y, dy)
                ctx.synchronize()
                for i in range(rows):
                    if j == 0:
                        reference[i] = y.unsafe_load(i)
                    elif reference[i] != y.unsafe_load(i):
                        raise Error("thread group size changed output")
        if iteration >= 0:
            print(samples)
    ctx.enqueue_copy(y, dy)
    ctx.synchronize()


def main() raises:
    validate[run_gpu]()
