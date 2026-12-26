"""Fetch and SHA-256 verify the checkpoints used by the benchmark suite."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
dest = ROOT / ".cache/models"
pins = json.loads((ROOT / "engine/models.json").read_text())["repositories"]
parser = argparse.ArgumentParser(description=__doc__)
selection = parser.add_mutually_exclusive_group()
selection.add_argument("--all", action="store_true", help="include the 4B checkpoint and SmolLM2")
selection.add_argument("--4b", dest="qwen4b", action="store_true", help="only the default Qwen3.5-4B GGUF")
selection.add_argument("--moe", action="store_true", help="only Qwen3.5-35B-A3B Q3_K_M (16.36 GB)")
selection.add_argument("--thinker", action="store_true", help="only Muse Glimmer 1.5 30B IQ3_XXS (11.14 GB)")
parser.add_argument("--all-quants", action="store_true", help="fetch every pinned text quant for each selected model")
selection.add_argument("--qwen4-35b", action="store_true", help="Qwen4 Heretic v3 UD-Q4_K_XL, two shards (36.24 GB)")
args = parser.parse_args()
dest.mkdir(parents=True, exist_ok=True)
if args.qwen4_35b:
    pins = [next(r for r in pins if r["repo"] == "OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v3-GGUF")]
elif args.thinker:
    pins = [next(r for r in pins if r["repo"] == "aimlapi/Muse-Glimmer-1.5-30B-Uncensored-GGUF")]
elif args.moe:
    pins = [next(r for r in pins if r["base"] == "Qwen/Qwen3.5-35B-A3B")]
elif args.qwen4b:
    pins = [next(r for r in pins if r["base"] == "Qwen/Qwen3.5-4B")]
elif args.all:
    pins = [r for r in pins if not r.get("opt_in")]
else:
    pins = pins[:1]
for repo in pins:
    names = repo["files"] if args.all_quants else repo.get("default_files", repo["files"])
    for filename in names:
        digest = repo["files"][filename]
        local = dest / repo.get("local_names", {}).get(filename, filename)
        snapshot = ROOT / ".cache/q4moe" / filename if args.qwen4_35b else local
        if not local.exists() and not snapshot.exists():
            cmd = [
                "hf",
                "download",
                repo["repo"],
                filename,
                "--revision",
                repo["revision"],
                "--json",
            ]
            snapshot = Path(json.loads(subprocess.check_output(cmd, text=True))["path"]).resolve(
                strict=True
            )
        source = local if local.exists() else snapshot
        with source.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError(f"SHA-256 mismatch for {source}")
        if source != local:
            try:
                local.hardlink_to(snapshot)
            except OSError:
                local.symlink_to(snapshot)
        print(filename, digest)
