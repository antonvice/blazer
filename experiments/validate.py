"""Compare same-backend logits/greedy tokens and checkpointed Qwen hybrid state."""

import json
import os
import re
import struct
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".cache"
DEST = ROOT / "results/inference"
PROMPT = "The three primary colors of light are"
TEACHER = "List the first ten prime numbers, starting with"
MODEL = CACHE / "models"


def state_rows(path):
    raw = path.read_bytes()
    if not raw:
        return []
    # The pinned API adds an 8-byte sequence signature. For non-SWA Qwen35
    # PARTIAL_ONLY then serializes one recurrent cell, its conv history and S.
    count, _pos, nseq, transposed, layers = struct.unpack_from("<IiIII", raw, 8)
    if (count, nseq, transposed) != (1, 0, 0) or layers <= 0:
        raise ValueError("unexpected pinned recurrent-state layout")
    offset = 28
    rows = []
    while offset < len(raw):
        dtype, size = struct.unpack_from("<iQ", raw, offset)
        offset += 12
        if dtype != 0 or size % 4 or offset + size > len(raw):
            raise ValueError("unexpected recurrent tensor type or length")
        rows.append(np.frombuffer(raw, "<f4", size // 4, offset))
        offset += size
    return rows


def diff(a, b):
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("invalid numeric output")
    delta = np.abs(a - b)
    return float(delta.max()), float(np.sqrt(np.mean(delta * delta, dtype=np.float64)))


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    models = {
        "q4k": MODEL / "Qwen3.5-0.8B-Q4_K_M.gguf",
        "q8": MODEL / "Qwen3.5-0.8B-Q8_0.gguf",
        "q40": MODEL / "Qwen3.5-0.8B-Q4_0.gguf",
        "4b": MODEL / "Qwen3.5-4B-Q4_K_M.gguf",
        "smol": MODEL / "SmolLM2-135M-Instruct-Q4_K_M.gguf",
    }
    (CACHE / "validation").mkdir(parents=True, exist_ok=True)
    comparisons = []
    cases = [
        ("q4k", "cpu", PROMPT, 128),
        ("q4k", "gpu", PROMPT, 128),
        ("q40", "cpu", TEACHER, 128),
        ("q40", "gpu", TEACHER, 128),
        ("q8", "cpu", PROMPT, 128),
        ("q8", "gpu", PROMPT, 128),
        ("4b", "cpu", TEACHER, 32),
        ("smol", "cpu", "The capital of France is", 16),
    ]
    first_cpu = None
    for name, device, prompt, n in cases:
        paths = []
        for variant in ("stock", "mojo"):
            path = CACHE / "validation" / f"{name}-{device}-{variant}"
            log = path.with_suffix(".log")
            argv = [CACHE / "obj/probe", models[name], device, prompt, str(n), path]
            teacher = (
                first_cpu if name == "q4k" and device == "gpu" else (paths[0] if paths else None)
            )
            if teacher:
                argv.append(teacher / "tokens.txt")
            with log.open("w") as f:
                subprocess.run(
                    argv,
                    stdout=f,
                    stderr=f,
                    check=True,
                    env={
                        **os.environ,
                        "DYLD_LIBRARY_PATH": str(
                            CACHE / ("stock-bin" if variant == "stock" else "build/bin")
                        ),
                        "LAB_PACKED_Q4": "1",
                        "LAB_TRACE": "1",
                        "LAB_VARIANT": variant,
                    },
                )
            paths.append(path)
        if name == "q4k" and device == "cpu":
            first_cpu = paths[0]
        pairs = [(*paths, "same backend")]
        if name == "q4k" and device == "gpu":
            pairs.append((first_cpu, paths[1], "CPU stock vs Metal Mojo"))
        for ref, candidate, comparison in pairs:
            ids = [np.loadtxt(p / "tokens.txt", dtype=int, ndmin=1) for p in (ref, candidate)]
            logits = [
                np.memmap(p / "logits.f32", np.float32, mode="r").reshape(n, -1)
                for p in (ref, candidate)
            ]
            deltas = [diff(a, b) for a, b in zip(*logits)]
            log = candidate.with_suffix(".log").read_text()
            states = []
            if "general.architecture str              = qwen35" in log:
                for file in sorted(ref.glob("state-*.bin")):
                    aa, bb = state_rows(file), state_rows(candidate / file.name)
                    if not aa or len(aa) != len(bb):
                        raise ValueError("missing state")
                    result = [diff(a, b) for a, b in zip(aa, bb)]
                    states.append(
                        {
                            "step": int(file.stem.split("-")[1]),
                            "tensors": len(aa),
                            "max_abs": max(r[0] for r in result),
                            "max_row_rmse": max(r[1] for r in result),
                        }
                    )
            comparisons.append(
                {
                    "model": name,
                    "filename": models[name].name,
                    "device": device,
                    "comparison": comparison,
                    "prompt": prompt,
                    "steps": n,
                    "greedy_match": int(sum(ids[0] == ids[1])),
                    "logits_max_abs": max(r[0] for r in deltas),
                    "logits_max_step_rmse": max(r[1] for r in deltas),
                    "state": states,
                    "architecture": re.search(r"general.architecture str\s+= (\S+)", log)[1],
                    "graph_ops": re.findall(r"lab graph: (\w+)", log),
                    "kernels": re.findall(r"lab CPU kernel: (\w+)", log),
                    "reference_text": (ref / "text.txt").read_text(errors="replace")[:180],
                }
            )
            record = comparisons[-1]
            if comparison == "same backend":
                if "dense_swiglu" not in record["graph_ops"]:
                    raise ValueError("shared Mojo FFN did not execute")
                if (
                    record["greedy_match"] != n
                    or record["logits_max_abs"]
                    or any(r["max_abs"] for r in states)
                ):
                    raise ValueError(f"{name} {device}: mismatch against reference: {record}")
                if record["architecture"] == "qwen35" and {r["step"] for r in states} != {
                    0,
                    min(31, n - 1),
                    n - 1,
                }:
                    raise ValueError("missing recurrent state snapshot")
                if device == "cpu":
                    expected = {"weighted_rms"}
                    if record["architecture"] == "qwen35":
                        expected.add("gated_delta")
                    if name == "q4k":
                        expected.update(("packed_q4k", "packed_q5k", "packed_q6k"))
                    if name == "q8":
                        expected.add("packed_q8")
                    if name == "q40":
                        expected.add("packed_q4")
                    if expected.difference(record["kernels"]):
                        raise ValueError(
                            f"missing executed kernels: {expected.difference(record['kernels'])}"
                        )
            print(json.dumps(comparisons[-1]), flush=True)
            (DEST / "validation.tmp").write_text(json.dumps(comparisons, indent=2) + "\n")

    (DEST / "validation.tmp").replace(DEST / "validation.json")


if __name__ == "__main__":
    main()
