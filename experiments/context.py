"""Same prompt token IDs at three context lengths on the local Metal engines."""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "engine"))
from launch import CACHE, command, request, session

PASSAGE = "朝の駅にはまだ誰もいなかった。窓から海を見ると、小さな船がゆっくりと港を出ていった。旅人は手帳を開き、今日の天気と電車の時刻を書き留めた。\n"
LENGTHS = (128, 1024, 4096)
DEST = ROOT / "results/inference/context.json"


def run_gguf(engine, lengths=LENGTHS, trials=3, capture_tokens=False):
    config = {
        "model": str(CACHE / "models/Qwen3.5-0.8B-Q4_K_M.gguf"),
        "device": "MTL0",
        "context": 4608,
        "threads": 4,
        "mtp_active": False,
        "projector": None,
    }
    cmd = command(config)
    if engine == "stock":
        cmd[0] = str(CACHE / "stock-bin/llama-server")
    env = dict(os.environ, LAB_VARIANT=engine, LAB_PACKED_Q4="0")
    if engine == "stock":
        env["DYLD_LIBRARY_PATH"] = str(CACHE / "stock-bin")
    rows = []
    with session(cmd, env) as path:
        tokens = request(path, "/tokenize", {"content": PASSAGE, "add_special": False})["tokens"]
        (CACHE / "context-tokens.json").write_text(json.dumps(tokens))

        def measure(n, outputs):
            ids = (tokens * (n // len(tokens) + 1))[:n]
            data = request(
                path,
                "/completion",
                {
                    "prompt": ids,
                    "n_predict": outputs,
                    "ignore_eos": True,
                    "temperature": 0,
                    "cache_prompt": False,
                    "return_tokens": capture_tokens,
                },
            )
            t = data["timings"]
            if t["prompt_n"] != n or t["predicted_n"] != outputs:
                raise ValueError(t)
            if capture_tokens:
                if len(data["tokens"]) != outputs:
                    raise ValueError("missing generated IDs")
                t["token_sha256"] = hashlib.sha256(json.dumps(data["tokens"]).encode()).hexdigest()
            return t

        measure(128, 8)
        for i in range(trials):
            for n in lengths if i % 2 == 0 else lengths[::-1]:
                t = measure(n, 128)
                rows.append(
                    {
                        "engine": engine,
                        "trial": i,
                        "prompt": n,
                        "generated": 128,
                        "pp": t["prompt_per_second"],
                        "tg": t["predicted_per_second"],
                    }
                )
                if capture_tokens:
                    rows[-1]["token_sha256"] = t["token_sha256"]
    return rows


def run_mlx():
    from mlx_lm import load, stream_generate

    model, tokenizer = load(str(CACHE / "models/mlx-4bit"))
    tokenizer._eos_token_ids = set()
    tokens = json.loads((CACHE / "context-tokens.json").read_text())
    if tokenizer.encode(PASSAGE, add_special_tokens=False) != tokens:
        raise ValueError("tokenizers differ")

    def measure(n, outputs):
        ids = (tokens * (n // len(tokens) + 1))[:n]
        for response in stream_generate(
            model, tokenizer, ids, max_tokens=outputs, prefill_step_size=512
        ):
            pass
        if response.prompt_tokens != n or response.generation_tokens != outputs:
            raise ValueError(response)
        return response

    measure(128, 8)
    rows = []
    for i in range(3):
        for n in LENGTHS if i % 2 == 0 else LENGTHS[::-1]:
            r = measure(n, 128)
            rows.append(
                {
                    "engine": "mlx",
                    "trial": i,
                    "prompt": n,
                    "generated": 128,
                    "pp": r.prompt_tps,
                    "tg": r.generation_tps,
                }
            )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--recheck",
        action="store_true",
        help="compare the two GGUF engines in four alternating pairs at 1,024 input tokens",
    )
    args = parser.parse_args()
    rows = []
    if args.recheck:
        dest = DEST.with_name("context-recheck.json")
        for pair in range(4):
            for engine in ("stock", "mojo") if pair % 2 == 0 else ("mojo", "stock"):
                samples = run_gguf(engine, (1024,), trials=2, capture_tokens=True)
                rows.extend(dict(row, pair=pair) for row in samples)
                print(pair, engine, flush=True)
        if len({r["token_sha256"] for r in rows}) != 1:
            raise ValueError("continuations differ between paired Metal runs")
        dest.with_suffix(".tmp").write_text(json.dumps(rows, indent=2) + "\n")
        dest.with_suffix(".tmp").replace(dest)
        sys.exit(0)
    for engine in ("stock", "mojo", "mlx"):
        rows.extend(run_mlx() if engine == "mlx" else run_gguf(engine))
        DEST.with_suffix(".tmp").write_text(json.dumps(rows, indent=2) + "\n")
        print(engine, "passed", flush=True)
    DEST.with_suffix(".tmp").replace(DEST)
