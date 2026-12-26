"""Extract the first full-attention layer of the real document, or replay it with MLX."""
import hashlib
import json
from pathlib import Path
import sys
import time

import mlx.core as mx
import numpy as np

root = Path(".cache/affine-share")
points = (8192, 16384, 32768, 49152, 65536)
sha = lambda b: hashlib.sha256(b).hexdigest()


def capture():
    from mlx_lm.utils import load_model
    from tokenizers import Tokenizer

    model_dir = Path(".cache/bench001/mlx4")
    prompt = json.loads(Path(".cache/affine-long/65536.json").read_text())["prompt"]
    ref = json.loads(Path("research/affine-long/sources.json").read_text())["prompts"]["65536"]
    ids = Tokenizer.from_file(str(model_dir / "tokenizer.json")).encode(prompt, add_special_tokens=False).ids
    assert len(ids) == 65536 and sha(prompt.encode()) == ref["text"]
    assert sha(json.dumps(ids, separators=(",", ":")).encode()) == ref["ids"]
    mx.set_cache_limit(96 << 20)
    model, _ = load_model(model_dir, lazy=True)
    net = model.model
    cache = model.language_model.make_cache()[:3]
    layer = net.layers[3]
    a = layer.self_attn
    # Carry all three recurrent states. Only layer 3's inputs are needed.
    with (root / "kv.bin").open("wb") as history:
        for i in range(0, len(ids), 512):
            x = net.embed_tokens(mx.array([ids[i:i+512]]))
            for block, state in zip(net.layers[:3], cache):
                x = block(x, cache=state)
            x = layer.input_layernorm(x)
            k = a.k_norm(a.k_proj(x).reshape(1,512,4,256))
            k = a.rope(k.transpose(0,2,1,3), offset=i).transpose(0,2,1,3)
            v = a.v_proj(x).reshape(1,512,4,256)
            kv = mx.stack([k,v], axis=2)
            mx.eval(kv, [c.state for c in cache])
            assert kv.dtype == mx.bfloat16
            np.asarray(kv.view(mx.uint16)).tofile(history)
            end = i+512
            if end not in points:
                continue
            q, gate = mx.split(a.q_proj(x[:,-128:]).reshape(1,128,16,512),2,axis=-1)
            q = a.rope(a.q_norm(q).transpose(0,2,1,3),offset=end-128).transpose(0,2,1,3)
            pair = np.asarray(mx.stack([q,gate]).view(mx.uint16))
            pair.tofile(root / f"q{end}.bin")
            print(json.dumps(dict(kv=end, q_gate_sha256=sha(pair.tobytes()), ids=ref["ids"],
                                  peak=mx.get_peak_memory(), mlx=mx.__version__)),flush=True)


def replay(n):
    def bf(a):
        return mx.array(a).view(mx.bfloat16)
    hist = np.memmap(root / "kv.bin", np.uint16, "r", shape=(n,2,4,256))
    q, gate = np.fromfile(root / f"q{n}.bin",np.uint16).reshape(2,128,16,256)
    k,v = [bf(hist[:,i].copy()).transpose(1,0,2)[None] for i in range(2)]
    q, gate = bf(q).transpose(1,0,2)[None], bf(gate)
    mx.eval(k,v,q,gate)
    mx.clear_cache()
    baseline = mx.get_active_memory()
    mx.reset_peak_memory()
    def run():
        y = mx.fast.scaled_dot_product_attention(q,k,v,scale=1/16,mask="causal")
        return y[0].transpose(1,0,2)*mx.sigmoid(gate)
    result = run()
    mx.eval(result)
    np.asarray(result.astype(mx.float32)).tofile(root / f"mlx{n}.bin")
    del result
    times = []
    for _ in range(8):
        start = time.perf_counter()
        mx.eval(run())
        times.append(1000*(time.perf_counter()-start))
    print(json.dumps(dict(kv=n, q=128, mlx=mx.__version__, ms=times, active=baseline,
                          peak=mx.get_peak_memory())),flush=True)
    mx.clear_cache()


if sys.argv[1] == "capture":
    capture()
else:
    for n in points if sys.argv[1]=="forward" else reversed(points):
        replay(n)
