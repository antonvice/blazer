"""Minimal MLX-LM adapter for the local comparison. No prompt reuse."""
import json
import sys
import time

from mlx_lm import load, stream_generate

model, tokenizer = load(sys.argv[1])
print("Ready", file=sys.stderr, flush=True)
for line in sys.stdin:
    req = json.loads(line)
    start = time.perf_counter()
    ids = tokenizer.encode(req["prompt"], add_special_tokens=False)
    tokens, text = [], []
    for r in stream_generate(model, tokenizer, ids, max_tokens=req["limit"]):
        if not tokens:
            first = time.perf_counter()
        if r.finish_reason != "stop":
            tokens.append(r.token)
        text.append(r.text)
    end = time.perf_counter()
    print(json.dumps(dict(text="".join(text), ids=ids, tokens=tokens,
                          ttft_ms=1000 * (first-start), ms=1000 * (end-start))), flush=True)
