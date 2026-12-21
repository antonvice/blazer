"""Measure host submission and wall time separately on the M4."""
from max.gpu import global_idx
from max.gpu.host import DeviceContext
from max.gpu.primitives import warp
from std.ffi import external_call
from std.sys import argv
from std.time import perf_counter_ns
from ffn_gpu import fused
from ffn_lane import Floats, Pair, projection, swiglu, validate
from ffn_pack import Bytes

comptime Out = Pointer[Float32, MutUntrackedOrigin]
comptime Words = Pointer[UInt32, MutUntrackedOrigin]
comptime count = 16 * 1024 * 1024


def signal(y: Out):
    y.unsafe_store(0, Float32(17))


def stream(src: Pointer[UInt32, ImmUntrackedOrigin], dst: Words):
    var offset = global_idx.x * 4
    dst.unsafe_store(offset, src.unsafe_load[width=4](offset))


def stripe(src: Bytes, n: Int) -> List[UInt8]:
    # Each warp needs eight 8-byte headers followed by 256 contiguous data
    # bytes. Preserve every scale, minimum and nibble in the packed input.
    var buf = List[UInt8](length=n * 40, fill=0)
    var dst = buf.unsafe_ptr()
    for i in range(n):
        var base = (i // 8) * 320
        dst.unsafe_store(base + (i % 8) * 8, src.unsafe_load[width=8](i * 40))
        comptime for j in range(2):
            dst.unsafe_store(
                base + 64 + (i % 8) * 32 + j * 16,
                src.unsafe_load[width=16](i * 40 + 8 + j * 16),
            )
    return buf^


def striped(gate: Bytes, up: Bytes, x: Floats, y: Out, groups: Int32):
    var tid = global_idx.x
    var row = tid >> 5
    var lane = tid & 31
    var part = lane >> 2
    var delta = 64 + lane * 8 - part * 8 - 8
    var acc = Pair(0)
    for i in range(part, Int(groups), 8):
        var offset = i * 64 + (lane & 3) * 8
        var lo = x.unsafe_load[width=8](offset)
        var hi = x.unsafe_load[width=8](offset + 32)
        var sums = Pair(lo.reduce_add(), hi.reduce_add())
        var h = (row * Int(groups) + i - part) * 40 + part * 8
        acc[0] += projection(gate.unsafe_offset(h), delta, lo, hi, sums)
        acc[1] += projection(up.unsafe_offset(h), delta, lo, hi, sums)
    var a = warp.sum(acc[0])
    var b = warp.sum(acc[1])
    if lane == 0:
        y.unsafe_store(row, swiglu(a, b))


def run(gate: Bytes, up: Bytes, x: Floats, y: Out, rows: Int, groups: Int) raises:
    if rows % 4 or groups % 8:
        raise Error("expected aligned rows and eight groups per stripe")
    var start = perf_counter_ns()
    var sg = stripe(gate, rows * groups)
    var su = stripe(up, rows * groups)
    print("stripe_ns", Int(perf_counter_ns() - start))
    var ctx = DeviceContext()
    var dg = ctx.enqueue_create_buffer[DType.uint8](rows * groups * 40)
    var du = ctx.enqueue_create_buffer[DType.uint8](rows * groups * 40)
    var pg = ctx.enqueue_create_buffer[DType.uint8](rows * groups * 40)
    var pu = ctx.enqueue_create_buffer[DType.uint8](rows * groups * 40)
    var dx = ctx.enqueue_create_buffer[DType.float32](groups * 64)
    var dy = ctx.enqueue_create_buffer[DType.float32](rows)
    var src = ctx.enqueue_create_buffer[DType.uint32](count)
    var dst = ctx.enqueue_create_buffer[DType.uint32](count)
    var test = List[UInt32](length=count, fill=0)
    for i in range(count):
        test[i] = UInt32(i) * 2654435761
    ctx.enqueue_copy(src, test.unsafe_ptr())
    ctx.enqueue_copy(dg, gate)
    ctx.enqueue_copy(du, up)
    ctx.enqueue_copy(pg, sg.unsafe_ptr())
    ctx.enqueue_copy(pu, su.unsafe_ptr())
    ctx.enqueue_copy(dx, x)
    ctx.synchronize()
    _ = sg^
    _ = su^
    var tiny = ctx.compile_function[signal]()
    var copy = ctx.compile_function[stream]()
    var ffn = ctx.compile_function[fused]()
    var alt = ctx.compile_function[striped]()
    var reference = List[Float32](length=rows, fill=0)
    for r in range(-10, 30):
        for j in range(10):
            # Ten combinations of operation and fence frequency.
            var k = (r + 10 + j) % 10
            var op = k % 5
            var n = 1 if k < 5 else 8
            var t0 = perf_counter_ns()
            for _i in range(n):
                if op == 0:
                    ctx.enqueue_function(tiny, dy, grid_dim=1, block_dim=1)
                elif op == 1:
                    ctx.enqueue_function(copy, src, dst, grid_dim=count // 512, block_dim=128)
                elif op == 2:
                    if not external_call["stock_enqueue", Int32]():
                        raise Error("ggml graph submission failed")
                elif op == 3:
                    ctx.enqueue_function(ffn, dg, du, dx, dy, Int32(groups),
                                         grid_dim=rows // 4, block_dim=128)
                else:
                    ctx.enqueue_function(alt, pg, pu, dx, dy, Int32(groups),
                                         grid_dim=rows // 4, block_dim=128)
            var t1 = perf_counter_ns()
            if op == 2:
                external_call["stock_wait", NoneType]()
            else:
                ctx.synchronize()
            var t2 = perf_counter_ns()
            if r >= 0:
                print(r, op, n, Int(t1 - t0), Int(t2 - t0))
            elif r == -10 and k == 3:
                ctx.enqueue_copy(reference.unsafe_ptr(), dy)
                ctx.synchronize()
            elif r == -1 and op >= 3:
                ctx.enqueue_copy(y, dy)
                ctx.synchronize()
                for i in range(rows):
                    if y.unsafe_load(i) != reference[i]:
                        raise Error("striped result changed")
            elif r == -1 and op == 0:
                ctx.enqueue_copy(y, dy)
                ctx.synchronize()
                if y.unsafe_load(0) != 17:
                    raise Error("marker dispatch failed")
    for i in range(count):
        test[i] = 0
    ctx.enqueue_copy(test.unsafe_ptr(), dst)
    ctx.synchronize()
    for i in range(count):
        if test[i] != UInt32(i) * 2654435761:
            raise Error("incorrect buffer copy")
    ctx.enqueue_function(alt, pg, pu, dx, dy, Int32(groups), grid_dim=rows // 4, block_dim=128)
    ctx.enqueue_copy(y, dy)
    ctx.synchronize()


def main() raises:
    if len(argv()) != 2:
        raise Error("expected a captured feed-forward layer")
    try:
        if not external_call["stock_init", Int32]((argv()[1] + "\0").unsafe_ptr()):
            raise Error("stock graph must match the capture")
        validate[run]()
    finally:
        external_call["stock_free", NoneType]()
