"""Locate the pinned source checkout or unpack the verified release archive."""

import hashlib
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
pin = json.loads((ROOT / "engine/models.json").read_text())["llama_source"]
cache = ROOT / ".cache"
cache.mkdir(exist_ok=True)


def checkout_revision(directory):
    metadata = directory / "UNSLOTH_PREBUILT_INFO.json"
    if metadata.is_file():
        return json.loads(metadata.read_text())["source_commit"]
    if (directory / ".git").exists():
        return subprocess.check_output(
            ["git", "-C", directory, "rev-parse", "HEAD"], text=True
        ).strip()
    return None


def source():
    selected = os.environ.get("LLAMA_SRC")
    directory = Path(selected or "~/.unsloth/llama.cpp").expanduser().absolute()
    if directory.is_dir() and checkout_revision(directory) == pin["revision"]:
        return directory
    if selected:
        raise ValueError(f"LLAMA_SRC must point to the pinned source revision {pin['revision']}")
    target = cache / ("source-" + pin["revision"])
    if (target / "include/llama.h").is_file():
        return target
    # Extraction is restricted to a temporary directory. Publish a complete
    # source tree atomically so a failed transfer can be retried safely.
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        archive = Path(tmp) / "source.tar.gz"
        urllib.request.urlretrieve(pin["archive"], archive)
        with archive.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != pin["archive_sha256"]:
                raise ValueError("llama.cpp source archive failed SHA-256 verification")
        unpack = Path(tmp) / "unpacked"
        with tarfile.open(archive, "r:gz") as f:
            f.extractall(unpack, filter="data")
        dirs = [
            p.parents[1]
            for p in unpack.rglob("llama.h")
            if p.parent.name == "include" and (p.parents[1] / "ggml/src").is_dir()
        ]
        if len(dirs) != 1:
            raise ValueError("unexpected llama.cpp source archive layout")
        try:
            dirs[0].rename(target)
        except OSError:
            if not (target / "include/llama.h").is_file():
                raise
    return target


if __name__ == "__main__":
    try:
        print(source())
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        sys.exit(str(error))
