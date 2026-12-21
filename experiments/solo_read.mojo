"""Stream the same byte count as 32 Q4_K gate and up pairs on the M4."""
from max.gpu.host import DeviceContext
from std.time import perf_counter_ns
from traffic_read import checksum


def main() raises:
    var ctx = DeviceContext()
    var kernel = ctx.compile_function[checksum]()
    comptime size = 32 * 2 * 9216 * 10 * 144
    comptime count = size // 4
    var host = List[UInt32](length=count, fill=0)
    for i in range(count):
        host[i] = UInt32(i) * 2654435761
    var src = ctx.enqueue_create_buffer[DType.uint32](count)
    var dst = ctx.enqueue_create_buffer[DType.uint32](count // 128)
    ctx.enqueue_copy(src, host.unsafe_ptr())
    ctx.synchronize()
    for r in range(-3, 27):
        var t = perf_counter_ns()
        ctx.enqueue_function(kernel, src, dst, grid_dim=size // 2048, block_dim=128)
        ctx.synchronize()
        var elapsed = perf_counter_ns() - t
        if r >= 0:
            print(r, size, Int(elapsed))
    ctx.enqueue_copy(host.unsafe_ptr(), dst)
    ctx.synchronize()
    for i in range(size // 512):
        if host[i] != UInt32(i * 128 * 128 + 8128) * 2654435761:
            raise Error("Bad checksum in block ", i)
