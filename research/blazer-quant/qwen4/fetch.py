"""Fetch the two matched GGUFs. Reuse a verified copy of the shared embedding table."""
import hashlib
import json
import subprocess
from pathlib import Path

pins = json.loads(Path(__file__).with_name("pins.json").read_text())
dest = Path(".cache/quant/q4-publishers")
dest.mkdir(parents=True, exist_ok=True)
known = {p["sha256"]: f for f, p in pins["oracomputing"]["files"].items()}
source = next(Path(".cache/q4moe").glob("Qwen4-35B-A3B-*-UD-Q4_K_XL-00002-of-00002.gguf"), None)
verified = {}
if source:
    with source.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest in known:
        verified[digest] = source.resolve()
for author in ("oracomputing", "unsloth"):
    pin = pins[author]
    for name, info in pin["files"].items():
        target = dest / Path(name).name
        digest = info["sha256"]
        path = target if target.exists() else verified.get(digest)
        if path is None:
            print("Fetching", name, flush=True)
            cmd = ["hf", "download", pin["repo"], name, "--revision", pin["revision"], "--json"]
            path = Path(json.loads(subprocess.check_output(cmd, text=True))["path"]).resolve(strict=True)
        if path.stat().st_size != info["size"]:
            raise ValueError(f"Size mismatch for {name}")
        if path.resolve() != verified.get(digest):
            with path.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                    raise ValueError(f"Hash mismatch for {name}")
            verified[digest] = path.resolve()
        if path != target:
            target.symlink_to(path)
        print("Verified", target, flush=True)
