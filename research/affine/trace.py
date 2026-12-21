"""Compare a 4-bit prompt against the saved intermediate Metal buffers."""
import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm import load
from mlx_lm.models.qwen3_next import swiglu

base = Path(".cache/affine")
trace = base / "fixed"
model, tok = load(".cache/bench001/mlx4")
prompt = json.loads((base / "tasks").read_text().splitlines()[0])["prompt"]
ids = tok.encode(prompt, add_special_tokens=False)


def compare(i, name, ref):
    path = trace / (f"{i}-{name}" if i else name)
    a = np.fromfile(path, np.float32).astype(np.float64)
    b = np.asarray(ref.astype(mx.float32)).ravel().astype(np.float64)
    assert a.size == b.size
    if i == 0 and name in ("embedding", "pre"):
        np.testing.assert_array_equal(a, b)
    norm = np.linalg.norm
    err = norm((a-b).reshape(len(ids), -1), axis=1) / norm(b.reshape(len(ids), -1), axis=1)
    print(i, name, "by-token", np.round(err[[0, 1, -1]], 4),
          round(norm(a-b)/norm(b), 6), round(np.dot(a, b)/norm(a)/norm(b), 6),
          np.sum(a != b), a[:2], b[:2])


x = model.model.embed_tokens(mx.array([ids]))
for i, layer in enumerate(model.model.layers):
    if i < 5 or i in (7, 15, 23, 31):
        compare(i, "embedding", x)
    if i == 0:
        y = layer.input_layernorm(x)
        compare(i, "pre", y)
        att = layer.linear_attn
        qkv = att.in_proj_qkv(y)
        cv = nn.silu(att.conv1d(mx.pad(qkv, [(0, 0), (3, 0), (0, 0)])))
        compare(i, "conv", mx.concatenate([cv, att.in_proj_z(y), att.in_proj_b(y), att.in_proj_a(y)], -1))
        # Hold the post-attention input fixed to compare the FFN in isolation.
        z = mx.array(np.fromfile(trace/"post", np.float32).reshape(1, len(ids), -1)).astype(mx.bfloat16)
        compare(i, "swiglu", swiglu(layer.mlp.gate_proj(z), layer.mlp.up_proj(z)))
        compare(i, "post", layer.post_attention_layernorm(x + att(y)))
    x = layer(x, mask=None if layer.is_linear else "causal")
print("top", mx.argmax(model.model.embed_tokens.as_linear(model.model.norm(x[:, -1:]))).item())
