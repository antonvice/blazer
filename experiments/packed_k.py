"""Check the five repacked quantized matvecs against the pinned ARM library."""

import ctypes
import sys
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parents[1]
stock = ctypes.CDLL(str(root / ".cache/stock-bin/libggml-cpu.dylib"))
candidate = ctypes.CDLL(
    sys.argv[1] if len(sys.argv) > 1 else str(root / ".cache/build/bin/libggml-cpu.dylib")
)
ptr = ctypes.c_void_p
integer = ctypes.c_int
candidate.lab_packed_k.argtypes = [integer, integer, ptr, ptr, ptr, integer]
rng = np.random.default_rng(173)

for bits, size in [(4, 1152), (5, 1408), (6, 1680)]:
    ref = getattr(stock, f"ggml_gemv_q{bits}_K_8x8_q8_K")
    ref.argtypes = [integer, ptr, ctypes.c_size_t, ptr, ptr, integer, integer]
    for n in (256, 768, 1024, 3584):
        for rows in (8, 16, 40):
            for _ in range(3):
                weights = rng.integers(256, size=(rows // 8, n // 256, size), dtype=np.uint8)
                scale_bytes = 16 if bits == 6 else 32
                weights[:, :, :scale_bytes].view(np.float16)[:] = rng.uniform(
                    -0.5, 0.5, (rows // 8, n // 256, scale_bytes // 2)
                )
                activations = rng.integers(256, size=(n // 256, 292), dtype=np.uint8)
                activations[:, :4].view(np.float32)[:] = rng.uniform(-0.25, 0.25, (n // 256, 1))
                values = activations[:, 4:260].view(np.int8).reshape(-1, 16, 16)
                activations[:, 260:].view(np.int16)[:] = values.sum(axis=2)
                expected, actual = np.empty(rows, np.float32), np.empty(rows, np.float32)
                ref(
                    n,
                    expected.ctypes.data,
                    rows,
                    weights.ctypes.data,
                    activations.ctypes.data,
                    1,
                    rows,
                )
                candidate.lab_packed_k(
                    bits, n, actual.ctypes.data, weights.ctypes.data, activations.ctypes.data, rows
                )
                np.testing.assert_array_equal(actual, expected, err_msg=f"Q{bits}_K {rows}x{n}")
    print(f"Q{bits}_K: 36 random matrices matched exactly")

for bits, size in [(4, 72), (8, 136)]:
    fn = getattr(candidate, f"lab_packed_q{bits}")
    fn.argtypes = [integer, ptr, ptr, ptr, integer]
    ref = getattr(stock, f"ggml_gemv_q{bits}_0_4x8_q8_0")
    ref.argtypes = [integer, ptr, ctypes.c_size_t, ptr, ptr, integer, integer]
    for n in (32, 96, 1024, 3584):
        for rows in (4, 8, 20):
            for _ in range(3):
                w = rng.integers(256, size=(rows // 4, n // 32, size), dtype=np.uint8)
                x = rng.integers(256, size=(n // 32, 34), dtype=np.uint8)
                w[:, :, :8].view(np.float16)[:] = rng.uniform(-1, 1, (rows // 4, n // 32, 4))
                x[:, :2].view(np.float16)[:] = rng.uniform(-1, 1, (n // 32, 1))
                expected, actual = np.empty(rows, np.float32), np.empty(rows, np.float32)
                ref(n, expected.ctypes.data, rows, w.ctypes.data, x.ctypes.data, 1, rows)
                fn(n, actual.ctypes.data, w.ctypes.data, x.ctypes.data, rows)
                np.testing.assert_array_equal(actual, expected)
    print(f"Q{bits}_0: 36 random matrices matched exactly")
