"""Check and time the archived Q6_K vocabulary projection against the pinned ARM primitive."""

import csv
import ctypes
from pathlib import Path
from time import perf_counter_ns

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".cache"


def expand(weights):
    """Reconstruct signed six-bit weights in SDOT's row and byte order."""
    result = np.empty((len(weights), 2192), np.uint8)
    result[:, :144] = weights[:, :144]
    for start in range(0, len(weights), 1024):
        group = weights[start : start + 1024]
        out = result[start : start + 1024, 144:].reshape(-1, 16, 4, 8, 4)
        low = group[:, 144:1168].reshape(-1, 2, 8, 8, 8)
        high = group[:, 1168:].reshape(-1, 2, 4, 8, 8)
        for half in range(2):
            for subblock in range(4):
                lo = low[:, half, 2 * subblock : 2 * subblock + 2]
                stripe = 2 * (subblock % 2)
                hi = high[:, half, stripe : stripe + 2] >> (2 * (subblock // 2))
                quants = ((lo & 15) | ((hi & 3) << 4), (lo >> 4) | (hi & 48))
                for part, values in enumerate(quants):
                    signed = (values - 32).transpose(0, 1, 3, 2)
                    words = signed.reshape(len(group), 4, 4, 8).transpose(0, 1, 3, 2)
                    out[:, 8 * half + subblock + 4 * part] = words
    return result


def main():
    stock = ctypes.CDLL(str(CACHE / "stock-bin/libggml-cpu.dylib"))
    project = ctypes.CDLL(str(CACHE / "research/q6-head/bin/libggml-cpu.dylib"))
    ref, head = stock.ggml_gemv_q6_K_8x8_q8_K, project.lab_q6_expanded
    integer, ptr = ctypes.c_int, ctypes.c_void_p
    ref.argtypes = [integer, ptr, ctypes.c_size_t, ptr, ptr, integer, integer]
    head.argtypes = [integer, ptr, ptr, ptr, integer]
    ref.restype = head.restype = None
    rng = np.random.default_rng(20261212)
    path = ROOT / "results/efficiency/q6-prototype.csv"
    with path.with_suffix(".tmp").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["rows", "columns", "round", "engine", "us"])
        for n, rows in (
            (256, 8),
            (768, 72),
            (1024, 3584),
            (3584, 1024),
            (1024, 248320),
        ):
            blocks = n // 256
            w = rng.integers(0, 256, (rows // 8 * blocks, 1680), dtype=np.uint8)
            w[:, :16].view(np.float16)[:] = rng.uniform(-1, 1, (len(w), 8))
            x = rng.integers(0, 256, (blocks, 292), dtype=np.uint8)
            x[:, :4].view(np.float32)[:] = rng.uniform(-1, 1, (blocks, 1))
            x[:, 260:].view(np.int16)[:] = (
                x[:, 4:260].view(np.int8).reshape(blocks, 16, 16).sum(2)
            )
            packed = expand(w)
            a, b = np.empty(rows, np.float32), np.empty(rows, np.float32)
            variants = [
                (
                    "ref",
                    ref,
                    (n, a.ctypes.data, rows, w.ctypes.data, x.ctypes.data, 1, rows),
                ),
                (
                    "mojo",
                    head,
                    (n, b.ctypes.data, packed.ctypes.data, x.ctypes.data, rows),
                ),
            ]
            for _, fn, args in variants:
                fn(*args)
            np.testing.assert_array_equal(a.view(np.uint32), b.view(np.uint32))
            count = 1 if rows >= 100000 else (12 if rows >= 1000 else 32)
            for i in range(11):
                for name, fn, args in variants if i % 2 == 0 else variants[::-1]:
                    start = perf_counter_ns()
                    for _ in range(count):
                        fn(*args)
                    writer.writerow(
                        [rows, n, i, name, (perf_counter_ns() - start) / count / 1000]
                    )
    path.with_suffix(".tmp").replace(path)


if __name__ == "__main__":
    main()
