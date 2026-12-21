"""MLX reference. Stack the same 32 matrices so each call streams a large weight set."""
import json
import sys
from time import perf_counter
import mlx.core as mx
import numpy as np

bits = int(sys.argv[1])
data = mx.load(f".cache/bench001/mlx{bits}/model.safetensors")
for role in ("gate", "down", "head"):
    keys = ["embed_tokens"] if role == "head" else [
        f"layers.{i}.mlp.{role}_proj" for i in range(32)
    ]
    w, s, b = (mx.concatenate([data[f"language_model.model.{key}.{part}"] for key in keys])
               for part in ("weight", "scales", "biases"))
    k = 9216 if role == "down" else 2560
    x = (((mx.arange(k) * 43 + 17) % 251 - 125) / 64).astype(mx.bfloat16)[None]
    mx.eval(x, w, s, b)
    for rep in range(-3, 15):
        start = perf_counter()
        y = mx.quantized_matmul(x, w, s, b, group_size=64, bits=bits, mode="affine")
        mx.eval(y)
        elapsed = 1000 * (perf_counter() - start)
        if rep >= 0:
            print(json.dumps(dict(engine="mlx", bits=bits, role=role, repeat=rep, ms=elapsed)))
    np.asarray(y.astype(mx.float32)).tofile(f".cache/affine/mlx{bits}{role}")
