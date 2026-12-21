"""Measure an existing local MLX snapshot, including single-stream TTFT and decode."""

import argparse
import hashlib
import importlib.metadata
import json
import os
import time
from pathlib import Path

from local_speed import CHECKS, PROMPT
from research import ROOT, save, sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    src = args.snapshot.resolve(strict=True)
    weights = sorted(src.glob("*.safetensors"))
    if not weights or not all(p.is_file() for p in weights):
        parser.error("provide a complete local MLX snapshot")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    from mlx_lm import load, stream_generate
    from mlx_lm.sample_utils import make_sampler

    model, tok = load(str(src))
    sampler = make_sampler(temp=0.0)

    def generate(ids, count):
        start = time.perf_counter()
        generated = []
        parts = []
        for response in stream_generate(
            model, tok, ids, max_tokens=count, sampler=sampler, prefill_step_size=512
        ):
            if not generated:
                first = time.perf_counter()
            generated.append(response.token)
            parts.append(response.text)
        end = time.perf_counter()
        return {
            "prompt_ids_sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
            "input": len(ids),
            "ids": generated,
            "text": "".join(parts),
            "seconds": end - start,
            "ttft_s": first - start,
            "decode_tps": (len(generated) - 1) / (end - first)
            if len(generated) > 1
            else None,
            "mlx_peak_GB": response.peak_memory,
        }

    warm = tok.encode("Warm up.", add_special_tokens=False)
    generate(warm, 4)
    corpus = (ROOT / ".cache/mac-release/corpus.txt").read_text()
    prompts = {
        "short": tok.encode(PROMPT, add_special_tokens=False),
        "document": tok.encode(corpus[:6000], add_special_tokens=False)[:512],
    }
    saved_eos = tok._eos_token_ids
    tok._eos_token_ids = set()
    rows = []
    try:
        for i in range(3):
            for key in list(prompts)[:: 1 if i % 2 == 0 else -1]:
                x = generate(prompts[key], 32)
                if len(x["ids"]) != 32:
                    raise RuntimeError("incomplete fixed output")
                rows.append({"trial": i + 1, "case": key, **x})
    finally:
        tok._eos_token_ids = saved_eos
    for key in prompts:
        if len({tuple(x["ids"]) for x in rows if x["case"] == key}) != 1:
            raise ValueError(f"greedy repeats differed on {key}")
    checks = {}
    for name, question, expected in CHECKS:
        ids = tok.apply_chat_template(
            [{"role": "user", "content": question}],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        answer = generate(ids, 32)["text"].strip()
        checks[name] = {
            "answer": answer,
            "expected": expected,
            "exact": answer.casefold() == expected.casefold(),
        }
    args.output.parent.mkdir(exist_ok=True, parents=True)
    save(
        args.output,
        {
            "snapshot": src.name,
            "weight_sha256": {p.name: sha(p) for p in weights},
            "config_sha256": sha(src / "config.json"),
            "quantization": json.loads((src / "config.json").read_text())[
                "quantization"
            ],
            "versions": {
                lib: importlib.metadata.version(lib) for lib in ("mlx", "mlx-lm")
            },
            "samples": rows,
            "checks": checks,
        },
    )


if __name__ == "__main__":
    main()
