"""Single-thread paired timings for the repacked ARM kernels at real model shapes."""

import csv
import ctypes
from pathlib import Path
from time import perf_counter_ns

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".cache"
out = ROOT / "results/inference/operators.csv"
stock = ctypes.CDLL(str(CACHE / "stock-bin/libggml-cpu.dylib"))
lab = ctypes.CDLL(str(CACHE / "build/bin/libggml-cpu.dylib"))
rng = np.random.default_rng(419)
ptr = ctypes.c_void_p
integer = ctypes.c_int
formats = [
    ("Q4_0", 4, 72),
    ("Q4_K", 4, 1152),
    ("Q5_K", 5, 1408),
    ("Q6_K", 6, 1680),
    ("Q8_0", 8, 136),
]
with out.with_suffix(".tmp").open("w") as stream:
    writer = csv.writer(stream)
    writer.writerow(["format", "rows", "columns", "round", "engine", "microseconds"])
    for fmt, bits, size in formats:
        kquant = fmt.endswith("_K")
        block, lanes = (256, 8) if kquant else (32, 4)
        shapes = [(3584, 1024), (1024, 3584)]
        if fmt in ("Q4_0", "Q6_K", "Q8_0"):
            shapes.append((248320, 1024))
        for rows, columns in shapes:
            blocks = columns // block
            w = rng.integers(256, size=(rows // lanes, blocks, size), dtype=np.uint8)
            # Initialize every packed scale to a finite normal half.
            scales = 16 if kquant and bits == 6 else (32 if kquant else 8)
            w[:, :, :scales].view(np.float16)[:] = np.float16(0.125)
            x = rng.integers(256, size=(blocks, 292 if kquant else 34), dtype=np.uint8)
            if kquant:
                x[:, :4].view(np.float32)[:] = 0.0625
                x[:, 260:].view(np.int16)[:] = (
                    x[:, 4:260].view(np.int8).reshape(-1, 16, 16).sum(axis=2)
                )
            else:
                x[:, :2].view(np.float16)[:] = 0.0625
            ref = getattr(
                stock,
                f"ggml_gemv_q{bits}_K_8x8_q8_K" if kquant else f"ggml_gemv_q{bits}_0_4x8_q8_0",
            )
            fn = getattr(lab, "lab_packed_k" if kquant else f"lab_packed_q{bits}")
            ref.argtypes = [integer, ptr, ctypes.c_size_t, ptr, ptr, integer, integer]
            fn.argtypes = ([integer] if kquant else []) + [integer, ptr, ptr, ptr, integer]
            a, b = np.empty(rows, np.float32), np.empty(rows, np.float32)
            refargs = (columns, a.ctypes.data, rows, w.ctypes.data, x.ctypes.data, 1, rows)
            args = ((bits,) if kquant else ()) + (
                columns,
                b.ctypes.data,
                w.ctypes.data,
                x.ctypes.data,
                rows,
            )
            ref(*refargs)
            fn(*args)
            np.testing.assert_array_equal(a, b)
            variants = [("stock", ref, refargs), ("mojo", fn, args)]
            for trial in range(9):
                for name, call, argv in variants if trial % 2 == 0 else variants[::-1]:
                    count = 1 if rows > 100000 else 6
                    start = perf_counter_ns()
                    for _ in range(count):
                        call(*argv)
                    writer.writerow(
                        [
                            fmt,
                            rows,
                            columns,
                            trial,
                            name,
                            (perf_counter_ns() - start) / count / 1000,
                        ]
                    )
            print(fmt, rows, columns, "passed", flush=True)
out.with_suffix(".tmp").replace(out)
