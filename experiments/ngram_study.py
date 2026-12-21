"""Compare prompt-lookup speculative decoding with regular greedy decoding on Metal."""

import argparse
import json
import os
import time
from pathlib import Path

from context import command, request, session
from prefix_study import ARMS, DEFAULT, ORDERS, PROJECT
from research import CACHE, REFERENCE, ROOT, binary_id, save, sha
from workload import machine

TEXT = (
    "An oak leaf has a central vein with smaller branches reaching each rounded lobe. "
    "The bark of an old oak breaks into long ridges. In autumn acorns drop into the grass "
    "beneath the tree. A young seedling first sends a root into the soil, then lifts a "
    "pair of leaves toward the light. After rain the roots absorb water and the green "
    "leaves use sunlight to turn carbon dioxide and water into sugars."
)
QUESTIONS = {
    "copy": "Complete the second copy word for word.\n\nFirst copy:\n"
    + TEXT
    + "\n\nSecond copy:\nAn oak leaf has a central vein",
    "new": "Explain, in one short paragraph for a gardener, how to tell an oak from a maple in winter.\nAnswer:",
}


def measure(arm, order):
    model = CACHE / "models/Qwen3.5-4B-Q4_K_M.gguf"
    reference = arm.startswith("reference")
    folder = REFERENCE if reference else PROJECT
    cmd = command(
        {
            "model": str(model),
            "device": "MTL0",
            "context": 512,
            "threads": 4,
            "mtp_active": False,
            "prompt_lookup": arm.endswith("-on"),
            "projector": None,
            "flash_attention": "on",
        }
    )
    cmd[0] = str(folder / "llama-server")
    env = dict(
        os.environ,
        DYLD_LIBRARY_PATH=str(folder),
        LAB_VARIANT="stock" if reference else "mojo",
        LAB_PACKED_Q4="0",
    )
    rows = {}
    with session(cmd, env) as path:
        request(
            path,
            "/completion",
            {
                "prompt": "Warmup.",
                "temperature": 0,
                "n_predict": 4,
                "cache_prompt": False,
            },
        )
        for key in order:
            ids = request(
                path, "/tokenize", {"content": QUESTIONS[key], "add_special": False}
            )["tokens"]
            start = time.perf_counter()
            result = request(
                path,
                "/completion",
                {
                    "prompt": ids,
                    "n_predict": 64,
                    "cache_prompt": False,
                    "temperature": 0,
                    "return_tokens": True,
                    "ignore_eos": True,
                },
            )
            elapsed = time.perf_counter() - start
            t = result["timings"]
            if (
                t["prompt_n"] != len(ids)
                or t["predicted_n"] != 64
                or len(result["tokens"]) != 64
            ):
                raise RuntimeError(f"incomplete {key} request: {t}")
            rows[key] = {
                "input_ids": ids,
                "output_ids": result["tokens"],
                "seconds": elapsed,
                "timings": t,
            }
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rounds", type=int, default=4)
    p.add_argument("--output", type=Path, default=DEFAULT / "ngram")
    args = p.parse_args()
    if args.rounds < 1:
        p.error("--rounds must be positive")
    args.output.mkdir(exist_ok=True, parents=True)
    filename = "Qwen3.5-4B-Q4_K_M.gguf"
    digest = sha(CACHE / "models" / filename)
    repos = json.loads((ROOT / "engine/models.json").read_text())["repositories"]
    if not any(r["files"].get(filename) == digest for r in repos):
        raise ValueError("4B weight digest differs from its pin")
    meta = {
        "machine": machine(),
        "model_sha256": digest,
        "project": binary_id(PROJECT),
        "reference": binary_id(REFERENCE),
        "prompts": QUESTIONS,
        "output": 64,
        "lookup_n": 4,
        "draft_m": 8,
        "threads": 4,
    }
    manifest = args.output / "environment.json"
    if manifest.exists() and json.loads(manifest.read_text()) != meta:
        raise ValueError("environment differs; use a new --output")
    save(manifest, meta)
    for i in range(args.rounds):
        file = args.output / f"round-{i + 1}.json"
        result = json.loads(file.read_text()) if file.exists() else {"runs": {}}
        for a in ORDERS[i % 4]:
            arm = ARMS[a]
            if arm not in result["runs"]:
                wall = time.time()
                awake = time.clock_gettime(time.CLOCK_UPTIME_RAW)
                obs = measure(arm, list(QUESTIONS)[:: 1 if i % 2 == 0 else -1])
                if (
                    time.time()
                    - wall
                    - (time.clock_gettime(time.CLOCK_UPTIME_RAW) - awake)
                    > 1
                ):
                    raise RuntimeError("sleep interrupted trial; rerun to resume")
                result["runs"][arm] = obs
                save(file, result)
                print(
                    i + 1,
                    arm,
                    [
                        (
                            k,
                            round(v["seconds"], 2),
                            v["timings"].get("draft_n_accepted", 0),
                        )
                        for k, v in obs.items()
                    ],
                    flush=True,
                )
        result["exact_ids"] = {
            k: all(
                (a[k]["input_ids"], a[k]["output_ids"])
                == (
                    result["runs"][ARMS[0]][k]["input_ids"],
                    result["runs"][ARMS[0]][k]["output_ids"],
                )
                for a in result["runs"].values()
            )
            for k in QUESTIONS
        }
        save(file, result)


if __name__ == "__main__":
    main()
