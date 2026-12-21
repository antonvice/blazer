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
parser.add_argument("--all", action="store_true", help="include the 4B checkpoint and SmolLM2")
args = parser.parse_args()
dest.mkdir(parents=True, exist_ok=True)
for repo in pins if args.all else pins[:1]:
    for filename, digest in repo["files"].items():
        local = dest / filename
        if not local.exists():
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
            # A hardlink avoids duplicating multi-GB artifacts, where supported.
            try:
                local.hardlink_to(snapshot)
            except FileExistsError:
                pass
            except OSError:
                local.symlink_to(snapshot)
        with local.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError(f"SHA-256 mismatch for {local}")
        print(filename, digest)
