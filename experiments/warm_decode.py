"""Time greedy CPU generation in three already-loaded servers on the same Mac."""

import fcntl
import hashlib
import json
import os
from contextlib import ExitStack
from itertools import permutations
from pathlib import Path
from statistics import median

from efficiency import command, request, session
from research import CACHE, REFERENCE, RESULTS, WORK, binary_id, save


def main():
    builds = {"llama.cpp": REFERENCE}
    for name in ("mapped-repack", "q6-head"):
        entry = json.loads((RESULTS / name / "manifest.json").read_text())["candidate"]
        builds[name] = Path(entry["binary"])
        if binary_id(builds[name]) != entry["binaries"]:
            raise ValueError(f"changed benchmark binary: {name}")
    cfg = {
        "model": str(CACHE / "models/Qwen3.5-0.8B-Q4_K_M.gguf"),
        "device": "cpu",
        "context": 512,
        "threads": 4,
        "mtp_active": False,
        "projector": None,
        "flash_attention": "on",
    }
    prompts = [
        "What is the difference between a rhombus and a rectangle? Give an example.",
        "Write a short Python function that returns the longest common prefix of two strings.",
        "Alice asks Bob why tides change over the course of a day. Write their conversation.",
    ]
    # Every build occupies first, second and third position four times.
    orders = list(permutations(builds))
    dst = RESULTS / "q6-head"
    rounds = []
    with (WORK / "run.lock").open("a") as lock, ExitStack() as stack:
        fcntl.flock(lock, fcntl.LOCK_EX)
        paths = {}
        for name, binary in builds.items():
            cmd = command(cfg)
            cmd[0] = str(binary / "llama-server")
            env = dict(
                os.environ,
                DYLD_LIBRARY_PATH=str(binary),
                LAB_PACKED_Q4="0",
                LAB_VARIANT="stock" if name == "llama.cpp" else "mojo",
            )
            env.pop("LAB_REPACK_CACHE", None)
            if name != "llama.cpp":
                env["LAB_REPACK_CACHE"] = str(CACHE / "packed-weights")
            paths[name] = stack.enter_context(session(cmd, env))

        def generate(name, prompt, count):
            return request(
                paths[name],
                "/completion",
                {
                    "prompt": prompt,
                    "n_predict": count,
                    "temperature": 0,
                    "cache_prompt": False,
                    "return_tokens": True,
                    "ignore_eos": True,
                },
            )

        for name in builds:
            generate(name, "Once upon a time", 16)
        for i, order in enumerate(orders + orders[::-1]):
            rows = {}
            for name in order:
                r = generate(name, prompts[i % len(prompts)], 96)
                assert len(r["tokens"]) == r["timings"]["predicted_n"] == 96
                rows[name] = {
                    "decode_ms": r["timings"]["predicted_ms"],
                    "tg": r["timings"]["predicted_per_second"],
                    "pp": r["timings"]["prompt_per_second"],
                    "prompt_n": r["timings"]["prompt_n"],
                    "ids_sha256": hashlib.sha256(
                        json.dumps(r["tokens"]).encode()
                    ).hexdigest(),
                }
            if len({(r["ids_sha256"], r["prompt_n"]) for r in rows.values()}) != 1:
                raise ValueError(f"generation mismatch in round {i + 1}")
            rounds.append({"prompt": prompts[i % len(prompts)], "results": rows})
            save(dst / "warm-decode.json", rounds)
            print(f"Warm decode {i + 1}/12", flush=True)
    summary = {}
    for name in builds:
        ratios = [
            r["results"][name]["tg"] / r["results"]["llama.cpp"]["tg"] for r in rounds
        ]
        summary[name] = {
            "median_tg": median(r["results"][name]["tg"] for r in rounds),
            "median_paired_tg_pct_vs_stock": 100 * (median(ratios) - 1),
            "wins_vs_stock": sum(r > 1 for r in ratios),
        }
    save(dst / "warm-decode-summary.json", summary)


if __name__ == "__main__":
    main()
