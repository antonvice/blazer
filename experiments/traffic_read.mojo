"""Read two Q6_K head-sized buffers on Metal. One checksum per 512 bytes."""
from max.gpu import global_idx
from max.gpu.host import DeviceContext
from max.gpu.primitives import warp
from std.time import perf_counter_ns


def checksum(src: Pointer[UInt32, ImmUntrackedOrigin], dst: Pointer[UInt32, MutUntrackedOrigin]):
    var i = global_idx.x
    var total = warp.sum(src.unsafe_load[width=4](i * 4).reduce_add())
    if (i & 31) == 0:
        dst.unsafe_store(i >> 5, total)


def main() raises:
    var ctx = DeviceContext()
    var kernel = ctx.compile_function[checksum]()
    comptime count = 248320 * 2100 // 4
    var host = List[UInt32](length=count, fill=0)
    for i in range(count):
        host[i] = UInt32(i) * 2654435761
    var src = ctx.enqueue_create_buffer[DType.uint32](count)
    var dst = ctx.enqueue_create_buffer[DType.uint32](count // 128)
    ctx.enqueue_copy(src, host.unsafe_ptr())
    ctx.synchronize()
    for r in range(-4, 24):
        for j in range(4):
            var case_id = (r + 4 + j) % 4
            var rows = 65536 if case_id & 1 else 248320
            var size = rows * 2100
            var passes = 4 if case_id >= 2 else 1
            var t = perf_counter_ns()
            for _p in range(passes):
                ctx.enqueue_function(kernel, src, dst, grid_dim=size // 2048, block_dim=128)
            ctx.synchronize()
            var elapsed = perf_counter_ns() - t
            if r >= 0:
                print(r, size, passes, Int(elapsed))
            elif r == -4:
                ctx.enqueue_copy(host.unsafe_ptr(), dst)
                ctx.synchronize()
                for i in range(size // 512):
                    var expected = UInt32(i * 128 * 128 + 8128) * 2654435761
                    if host[i] != expected:
                        raise Error("Bad checksum in block ", i)
