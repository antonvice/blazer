"""Evaluate a single inference candidate against the last accepted build on this Mac."""

import argparse
import csv
import fcntl
import filecmp
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from statistics import median

from efficiency import CACHE, ROOT, sample

RESULTS = ROOT / "results/research"
WORK = CACHE / "research"
REFERENCE = CACHE / "stock-bin"
STOCK = {"name": "llama.cpp", "binary": str(REFERENCE), "cache": False, "variant": "stock"}
PAIRS = 6
PROMPTS = (128, 1024)
OUTPUT = 64


def save(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def binary_id(folder):
    return {p.name: sha(p) for p in sorted(folder.iterdir()) if p.is_file() and not p.is_symlink()}


def parity(binary, cache, device, full):
    checks = []
    cases = [("Qwen3.5-0.8B-Q4_K_M.gguf", device, 32)]
    if full:
        cases = [
            (f"Qwen3.5-0.8B-{q}.gguf", d, 128)
            for q in ("Q4_K_M", "Q8_0", "Q4_0")
            for d in ("cpu", "MTL0")
        ]
        cases.extend(
            [
                ("Qwen3.5-4B-Q4_K_M.gguf", "cpu", 32),
                ("SmolLM2-135M-Instruct-Q4_K_M.gguf", "cpu", 16),
            ]
        )
    for model, dev, n in cases:
        with tempfile.TemporaryDirectory(dir=WORK) as tmp:
            root = Path(tmp)
            for mode, folder in [("stock", REFERENCE), ("mojo", binary)]:
                out = root / mode
                argv = [
                    CACHE / "obj/probe",
                    CACHE / "models" / model,
                    "cpu" if dev == "cpu" else "gpu",
                    "A small sailboat left the harbor before sunrise because",
                    str(n),
                    out,
                ]
                env = dict(
                    os.environ,
                    DYLD_LIBRARY_PATH=str(folder),
                    LAB_VARIANT=mode,
                    LAB_PACKED_Q4="0",
                    LAB_TRACE="1",
                )
                env.pop("LAB_REPACK_CACHE", None)
                if cache and mode == "mojo" and dev == "cpu":
                    env["LAB_REPACK_CACHE"] = str(cache)
                with (root / (mode + ".log")).open("w") as log:
                    result = subprocess.run(
                        argv, env=env, stdout=log, stderr=log, timeout=240, check=False
                    )
                if result.returncode:
                    raise RuntimeError((root / (mode + ".log")).read_text()[-2500:])
            files = sorted(p.name for p in (root / "stock").iterdir())
            if not {"logits.f32", "tokens.txt", "text.txt"} <= set(files):
                raise ValueError("incomplete reference capture")
            if model.startswith("Qwen") and (root / "stock" / "state-0.bin").stat().st_size < 1024:
                raise ValueError("missing reference recurrent state")
            for name in files:
                if not filecmp.cmp(root / "stock" / name, root / "mojo" / name, shallow=False):
                    raise ValueError(f"{model} {dev} differs in {name}")
            trace = (root / "mojo.log").read_text()
            checks.append(
                {
                    "model": model,
                    "device": dev,
                    "steps": n,
                    "identical_files": files,
                    "cpu_kernels": re.findall(r"lab CPU kernel: (\w+)", trace),
                }
            )
    return checks


def scored(pairs):
    latency = lambda r: sum(t["seconds"] for t in r["runs"])
    changes = lambda metric: [100 * (metric(b) / metric(a) - 1) for a, b in pairs]
    latency_pct = changes(latency)
    memory_pct = changes(lambda r: r["peak_physical"])
    enough = math.ceil(len(pairs) * 0.8)
    speed = median(latency_pct) <= -3 and sum(x < 0 for x in latency_pct) >= enough
    space = median(memory_pct) <= -8 and sum(x < 0 for x in memory_pct) >= enough
    return {
        "latency_pct": latency_pct,
        "memory_pct": memory_pct,
        "median_latency_pct": median(latency_pct),
        "median_peak_memory_pct": median(memory_pct),
        "decision": (
            "speed"
            if speed and median(memory_pct) <= 2
            else "memory"
            if space and median(latency_pct) <= 3
            else "discard"
        ),
    }


def run(args, run_dir):
    bins = WORK / args.name / "bin"
    shutil.copytree(CACHE / "build/bin", bins, symlinks=True)
    pins = json.loads((ROOT / "engine/models.json").read_text())
    model_name = "Qwen3.5-0.8B-Q4_K_M.gguf"
    if sha(CACHE / "models" / model_name) != pins["repositories"][0]["files"][model_name]:
        raise ValueError("GGUF digest differs from pinned baseline")
    env_digest = {
        p.name: sha(p)
        for p in [
            Path(__file__),
            ROOT / "experiments/efficiency.py",
            ROOT / "experiments/context.py",
            ROOT / "experiments/probe.cpp",
            ROOT / "experiments/footprint.cpp",
            ROOT / "engine/launch.py",
        ]
    }
    champion_file = RESULTS / ("champion-" + args.device + ".json")
    incumbent = json.loads(champion_file.read_text()) if champion_file.exists() else STOCK
    if incumbent.get("signature", env_digest) != env_digest:
        raise ValueError(
            "workload changed; archive the earlier research series before establishing a new one"
        )
    if "binaries" in incumbent and binary_id(Path(incumbent["binary"])) != incumbent["binaries"]:
        raise ValueError("incumbent binaries differ from its recorded snapshot")
    candidate = {
        "name": args.name,
        "binary": str(bins),
        "variant": "mojo",
        "cache": args.weight_cache,
        "binaries": binary_id(bins),
        "signature": env_digest,
    }
    source_dir = run_dir / "engine"
    shutil.copytree(ROOT / "engine", source_dir, ignore=shutil.ignore_patterns("__pycache__"))
    save(
        run_dir / "manifest.json",
        {
            "hypothesis": args.hypothesis,
            "incumbent": incumbent,
            "candidate": candidate,
            "source_hashes": {p.name: sha(p) for p in source_dir.iterdir() if p.is_file()},
            "model_sha256": pins["repositories"][0]["files"][model_name],
            "source_commit": pins["llama_source"]["revision"],
            "device": args.device,
            "input_lengths": PROMPTS,
            "output_length": OUTPUT,
            "pairs": PAIRS,
        },
    )
    cache = CACHE / "packed-weights"
    if args.weight_cache or incumbent["cache"]:
        cache.mkdir(parents=True, mode=0o700, exist_ok=True)
    save(
        run_dir / "smoke.json",
        parity(bins, cache if args.weight_cache else None, args.device, False),
    )
    pairs = []
    for i in range(PAIRS):
        rows = {}
        for name in ("incumbent", "candidate") if i % 2 == 0 else ("candidate", "incumbent"):
            config = incumbent if name == "incumbent" else candidate
            rows[name] = sample(
                config["variant"],
                args.device,
                "Q4_K_M",
                PROMPTS if i % 2 == 0 else PROMPTS[::-1],
                OUTPUT,
                cache if config["cache"] else None,
                Path(config["binary"]),
            )
        a, b = rows["incumbent"], rows["candidate"]
        if a["input_hash"] != b["input_hash"] or [r["token_hash"] for r in a["runs"]] != [
            r["token_hash"] for r in b["runs"]
        ]:
            raise ValueError(f"token mismatch in pair {i}")
        pairs.append((a, b))
        save(run_dir / "pairs.json", pairs)
        print(f"{args.name} pair {i + 1}/{PAIRS}", flush=True)
    result = scored(pairs)
    if result["decision"] != "discard":
        save(
            run_dir / "parity.json",
            parity(bins, cache if args.weight_cache else None, args.device, True),
        )
    return result, candidate, champion_file


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("name", help="unique short experiment name")
    ap.add_argument("hypothesis")
    ap.add_argument("--device", choices=("cpu", "MTL0"), default="cpu")
    ap.add_argument("--weight-cache", action="store_true")
    args = ap.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", args.name):
        ap.error("invalid experiment name")
    if args.weight_cache and args.device != "cpu":
        ap.error("weight packing applies to CPU")
    RESULTS.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    with (WORK / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run_dir = RESULTS / args.name
        run_dir.mkdir()
        try:
            result, candidate, champion_file = run(args, run_dir)
        except Exception as e:
            result = {"decision": "failed", "error": str(e)}
        save(run_dir / "result.json", result)
        ledger = RESULTS / "experiments.tsv"
        with ledger.open("a", newline="") as f:
            writer = csv.writer(f, delimiter="\t")
            if f.tell() == 0:
                writer.writerow(
                    ["name", "device", "decision", "latency_pct", "peak_memory_pct", "hypothesis"]
                )
            writer.writerow(
                [
                    args.name,
                    args.device,
                    result["decision"],
                    result.get("median_latency_pct", ""),
                    result.get("median_peak_memory_pct", ""),
                    args.hypothesis,
                ]
            )
        if result["decision"] in ("speed", "memory"):
            save(champion_file, candidate)
        print(json.dumps(result, indent=2))
        return int(result["decision"] == "failed")


if __name__ == "__main__":
    sys.exit(main())
