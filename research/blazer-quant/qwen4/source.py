"""Download only the original decoder shards and imatrix. The embedding shard is held fixed."""
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

pin = json.loads(Path(__file__).with_name("source.json").read_text())
dest = Path(".cache/quant/35b")
dest.mkdir(parents=True, exist_ok=True)
for name, spec in sorted(pin["files"].items(), key=lambda p: p[1]["size"]):
    target = dest / Path(name).name
    if not target.exists():
        if shutil.disk_usage(dest).free < spec["size"] + (28 << 30):
            raise SystemExit("Insufficient working space for decoder export")
        print("Fetching", name, flush=True)
        subprocess.run(["hf", "download", pin["repo"], name, "--revision", pin["revision"],
                        "--local-dir", str(dest), "--quiet"], check=True)
        src = dest / name
        if src != target:
            target.symlink_to(name)
    with target.open("rb") as f:
        if target.stat().st_size != spec["size"] or hashlib.file_digest(f, "sha256").hexdigest() != spec["sha256"]:
            raise ValueError("Hash mismatch for " + name)
    print("Verified", name, flush=True)
