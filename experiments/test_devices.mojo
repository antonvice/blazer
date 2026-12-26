"""Synthetic device inventories. No GPU needed."""
from devices import Device, choose


def main() raises:
    var gpus = List[Device]()
    assert choose(gpus, "auto").kind == "cpu"
    gpus.append(Device("cuda", "CUDA0", "busy", 200, 4096))
    gpus.append(Device("cuda", "CUDA1", "idle", 3900, 4096))
    assert choose(gpus, "auto").id == "CUDA1"
    assert choose(gpus, "CUDA0").id == "CUDA0"
    gpus.append(Device("rocm", "ROCm0", "radeon", 7900, 8192))
    assert choose(gpus, "auto").id == "ROCm0"
    assert choose(gpus, "cuda").id == "CUDA1"
    gpus.append(Device("metal", "MTL0", "Apple", 1500, 16384))
    assert choose(gpus, "auto").id == "MTL0"
    assert choose(gpus, "rocm").id == "ROCm0"
    assert choose(gpus, "cpu").id == "none"
    var failed = False
    try:
        _ = choose(gpus, "CUDA7")
    except:
        failed = True
    assert failed
    print("Synthetic device selection passed")
