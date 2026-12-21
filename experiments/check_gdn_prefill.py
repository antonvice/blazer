"""Verify the isolated Metal kernel against release and pristine full-state snapshots."""

import argparse
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

from fresh_prefill import DEST, MODEL, PROJECT
from mac_matrix import WORK, corpus
from research import CACHE, REFERENCE, ROOT, save, sha

VARIANTS = {
    "gdn-prefill": ("two-row", "two state rows per SIMD group"),
    "gdn-groups": ("eight-group", "eight SIMD groups per threadgroup"),
}


def operator_study(dest, trial, tmp):
    work = CACHE / trial
    variant, _ = VARIANTS[trial]
    blocks = []
    for n in (1, 31, 32, 128, 512):
        for pair in range(4):
            arms = [("project", PROJECT), (variant, work / "bin")]
            runs = {}
            for name, folder in arms if pair % 2 == 0 else reversed(arms):
                proc = subprocess.run(
                    [
                        work / "gdn-metal-bench",
                        str(n),
                        "write" if name == "project" else "compare",
                        str(tmp / f"{n}.bin"),
                    ],
                    env=dict(os.environ, DYLD_LIBRARY_PATH=str(folder)),
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=180,
                )
                if proc.returncode:
                    raise RuntimeError(proc.stderr[-2500:])
                runs[name] = json.loads(proc.stdout)
            exact = runs["project"]["output_sha256"] == runs[variant]["output_sha256"]
            if trial == "gdn-groups" and not exact:
                raise ValueError(f"different operator output at {n}")
            blocks.append({"input": n, "pair": pair, "runs": runs})
        save(dest / f"{trial}-operator.json", blocks)
        print("operator", n, "four pairs; final digest matched", exact, flush=True)


def model_drift(trial, dest, source):
    import numpy as np
    from validate import diff, state_rows

    summary = []
    doc = source.read_text()
    for offset, chars in ((0, 560), (24000, 980)):
        prompt = (
            doc[offset : offset + chars]
            + "\nThe parcel code is CEDAR-417. What is the parcel code?\nAnswer:"
        )
        with tempfile.TemporaryDirectory(dir=WORK) as tmp:
            base = Path(tmp)
            for name, folder in (
                ("oracle", REFERENCE),
                ("candidate", CACHE / trial / "bin"),
            ):
                out = base / name
                cmd = [CACHE / "obj/probe", MODEL, "gpu", prompt, "32", out]
                if name == "candidate":
                    cmd.append(base / "oracle/tokens.txt")
                env = dict(
                    os.environ,
                    DYLD_LIBRARY_PATH=str(folder),
                    LAB_PACKED_Q4="0",
                    LAB_VARIANT="stock" if name == "oracle" else "mojo",
                    GGML_METAL_FUSION_DEBUG="2",
                )
                proc = subprocess.run(
                    cmd, env=env, capture_output=True, text=True, check=False
                )
                if proc.returncode:
                    raise RuntimeError(proc.stderr[-2000:])
                inp = int(re.search(r"prompt=(\d+) steps=32", proc.stdout)[1])
                if name == "candidate" and VARIANTS[trial][1] not in proc.stderr:
                    raise ValueError("missing candidate kernel trace")
            roots = [base / "oracle", base / "candidate"]
            ids = [(d / "tokens.txt").read_text().splitlines() for d in roots]
            matrices = [
                np.fromfile(d / "logits.f32", dtype="<f4").reshape(32, -1)
                for d in roots
            ]
            deltas = [diff(a, b) for a, b in zip(*matrices, strict=True)]
            states = []
            for step in (0, 31):
                tensors = [state_rows(d / f"state-{step}.bin") for d in roots]
                errors = [diff(a, b) for a, b in zip(*tensors, strict=True)]
                states.append(
                    {
                        "step": step,
                        "tensors": len(errors),
                        "max_abs": max(x[0] for x in errors),
                        "max_tensor_rmse": max(x[1] for x in errors),
                    }
                )
            summary.append(
                {
                    "input": inp,
                    "output": 32,
                    "corpus_offset": offset,
                    "excerpt_chars": chars,
                    "top1_agreement": sum(a == b for a, b in zip(*ids, strict=True)),
                    "max_logit_abs": max(x[0] for x in deltas),
                    "max_logit_step_rmse": max(x[1] for x in deltas),
                    "state": states,
                }
            )
    save(
        dest / f"{trial}-drift.json",
        {
            "model_sha256": sha(MODEL),
            "corpus_sha256": sha(source),
            "probe_sha256": sha(CACHE / "obj/probe"),
            "candidate_metal_sha256": sha(CACHE / trial / "bin/libggml-metal.dylib"),
            "teacher": "pristine greedy IDs",
            "cases": summary,
        },
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=DEST)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--drift",
        action="store_true",
        help="measure full-model floating point error against a teacher-forced oracle",
    )
    mode.add_argument(
        "--operator", action="store_true", help="time the isolated GDN operation"
    )
    p.add_argument("trial", choices=VARIANTS)
    args = p.parse_args()
    variant, trace_text = VARIANTS[args.trial]
    args.output.mkdir(parents=True, exist_ok=True)
    if args.operator:
        with tempfile.TemporaryDirectory() as tmp:
            operator_study(args.output, args.trial, Path(tmp))
        return
    WORK.mkdir(exist_ok=True, parents=True)
    source = corpus()
    if args.drift:
        model_drift(args.trial, args.output, source)
        return
    candidate = CACHE / args.trial / "bin"
    library = candidate / "libggml-metal.dylib"
    result = {
        "candidate_metal_sha256": sha(library),
        "patch_sha256": sha(ROOT / f"experiments/{args.trial}.patch"),
        "probe_sha256": sha(CACHE / "obj/release-probe"),
        "cases": [],
    }
    keys = ("input_sha256", "ids", "prompt_snapshot", "final_snapshot")
    for size, n in (("4B", 32), ("4B", 993), ("0.8B", 513), ("4B", 4064)):
        model = CACHE / f"models/Qwen3.5-{size}-Q4_K_M.gguf"
        with tempfile.TemporaryDirectory(dir=WORK) as tmp:
            out = Path(tmp) / "output.json"
            runs = {}
            for name, folder in (
                ("project", PROJECT),
                (variant, candidate),
                ("reference", REFERENCE),
            ):
                env = dict(
                    os.environ,
                    DYLD_LIBRARY_PATH=str(folder),
                    DYLD_PRINT_LIBRARIES="1",
                    GGML_METAL_FUSION_DEBUG="2",
                    LAB_VARIANT="stock" if name == "reference" else "mojo",
                    LAB_PACKED_Q4="0",
                )
                with (Path(tmp) / "native.log").open("w+") as log:
                    proc = subprocess.run(
                        [
                            CACHE / "obj/release-probe",
                            model,
                            "MTL0",
                            str(n + 32),
                            "32",
                            source,
                            out,
                        ],
                        stdout=log,
                        stderr=log,
                        env=env,
                        timeout=900,
                        check=False,
                    )
                    log.seek(0)
                    msg = log.read()
                if proc.returncode:
                    raise RuntimeError(msg[-3500:])
                row = json.loads(out.read_text())
                # Both dyld and the dispatch message independently identify the selected library/path.
                active = [
                    int(x)
                    for x in re.findall(
                        re.escape(trace_text) + r" \((\d+) tokens\)", msg
                    )
                ]
                loaded = [
                    line
                    for line in msg.splitlines()
                    if line.startswith("dyld[") and "libggml-metal." in line
                ]
                if (
                    len(loaded) != 1
                    or Path(loaded[0].split()[-1]).resolve()
                    != (folder / "libggml-metal.dylib").resolve()
                    or ((name == variant) != bool(active))
                ):
                    raise RuntimeError(
                        f"unverified Metal dispatch: {name}, {loaded}, {set(active)}"
                    )
                runs[name] = {k: row[k] for k in keys} | {
                    "library": loaded[0].split()[-1],
                    "dispatches": len(active),
                    "chunk_sizes": sorted(set(active)),
                }
            exact = all(
                all(r[k] == runs["reference"][k] for k in keys) for r in runs.values()
            )
            result["cases"].append(
                {
                    "model": model.name,
                    "input": n,
                    "output": 32,
                    "exact": exact,
                    "runs": runs,
                }
            )
            save(args.output / f"{args.trial}-correctness.json", result)
            print(
                size,
                n,
                "exact",
                exact,
                variant + " chunks",
                runs[variant]["chunk_sizes"],
                flush=True,
            )
            if not exact:
                raise ValueError("candidate differs from the pristine native oracle")


if __name__ == "__main__":
    main()
