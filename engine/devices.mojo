"""Select only hardware the native GGUF backend actually registered."""
from std.ffi import external_call


@fieldwise_init
struct Device(Copyable, Movable):
    var kind: String
    var id: String
    var name: String
    var free_mib: Int
    var total_mib: Int


def devices() -> List[Device]:
    var result = List[Device]()
    var key = List[UInt8](length=32, fill=0)
    var label = List[UInt8](length=192, fill=0)
    var mem = List[Int](length=2, fill=0)
    var i = 0
    while True:
        var rc = external_call["blazer_device", Int32](i, key.unsafe_ptr(), label.unsafe_ptr(), mem.unsafe_ptr())
        i += 1
        if rc == 0:
            break
        if rc < 0:
            continue
        var id = String(unsafe_from_utf8_ptr=key.unsafe_ptr())
        var kind: String
        if id.startswith("MTL"):
            kind = "metal"
        elif id.startswith("CUDA"):
            kind = "cuda"
        elif id.startswith("ROCm"):
            kind = "rocm"
        else:
            continue
        result.append(Device(kind, id, String(unsafe_from_utf8_ptr=label.unsafe_ptr()), mem[0], mem[1]))
    return result^


def choose(gpus: List[Device], request: String) raises -> Device:
    var best = Device("cpu", "none", "CPU", 0, 0)
    if request == "cpu":
        return best^
    for gpu in gpus:
        if request != "auto" and request != gpu.kind and request != gpu.id:
            continue
        if best.kind == "cpu" or (gpu.kind == "metal" and best.kind != "metal") or (
            (gpu.kind == "metal") == (best.kind == "metal") and gpu.free_mib > best.free_mib
        ):
            best = gpu.copy()
    if best.kind == "cpu" and request != "auto":
        raise Error("Unavailable device ", request, ". See ./blazer devices for supported IDs")
    return best^
