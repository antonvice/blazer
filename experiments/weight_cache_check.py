"""Exercise cache corruption, concurrent publication and warm-hit numerical parity."""

import filecmp
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".cache"
BUILD = Path(os.environ.get("LAB_TEST_BINARY_DIR", CACHE / "build/bin"))
quant = CACHE / "models/Qwen3.5-0.8B-Q4_K_M.gguf"


def run(path, directory, stock=False):
    env = dict(
        os.environ,
        LAB_VARIANT="stock" if stock else "mojo",
        LAB_PACKED_Q4="0",
        DYLD_LIBRARY_PATH=str(CACHE / "stock-bin" if stock else BUILD),
        LAB_REPACK_CACHE=str(directory),
    )
    return subprocess.Popen(
        [
            CACHE / "obj/probe",
            quant,
            "cpu",
            "How many sides does a square have?",
            "6",
            path,
        ],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


with tempfile.TemporaryDirectory(dir=CACHE) as td:
    tmp = Path(td)
    cache = tmp / "weights"
    cache.mkdir(mode=0o700)
    source = tmp / "verified"
    source.mkdir(mode=0o700)
    if run(tmp / "populate", source).wait(120):
        raise ValueError("initial cache build failed")
    files = sorted(source.iterdir())
    if any(
        not p.is_file() or not re.fullmatch(r"[0-9a-f]{64}(?:\.sdot)?", p.name)
        for p in files
    ):
        raise ValueError("unexpected packed cache entry")
    if not files:
        raise ValueError("run a cached Q4_K_M model first")
    for p in files:
        os.link(p, cache / p.name)
    # Damage the private copy of an entry. Other experiments retain their originals.
    damaged = min(files, key=lambda p: p.stat().st_size)
    tmpfile = tmp / "damaged"
    shutil.copyfile(damaged, tmpfile)
    with tmpfile.open("r+b") as f:
        first = f.read(1)
        f.seek(0)
        f.write(bytes([first[0] ^ 255]))
    os.replace(tmpfile, cache / damaged.name)
    # Missing files as well as corrupt files must recover when two loaders race.
    missing = max(files, key=lambda p: p.stat().st_size)
    (cache / missing.name).unlink()
    proc = [run(tmp / n, cache) for n in ("a", "b")]
    try:
        for p in proc:
            if p.wait(120):
                raise ValueError("concurrent cache load failed")
    finally:
        for p in proc:
            if p.poll() is None:
                p.kill()
            p.wait()
    for name, stock in [("reference", True), ("warm", False)]:
        if run(tmp / name, cache, stock).wait(120):
            raise ValueError("reference check failed")
    for name in ("a", "b", "warm"):
        for p in (tmp / "reference").iterdir():
            if not filecmp.cmp(p, tmp / name / p.name, shallow=False):
                raise ValueError((name, p.name))
    for p in (missing, damaged):
        if not filecmp.cmp(p, cache / p.name, shallow=False):
            raise ValueError("entry was not restored")
    assert {p.name for p in files} == {p.name for p in cache.iterdir()}
    result = {
        "concurrent_writers": 2,
        "damaged_entry_restored": True,
        "missing_entry_restored": True,
        "missing_entry_kind": missing.suffix or "primary",
        "same_as_reference": ["logits", "tokens", "text", "recurrent_state"],
        "warm_hit_verified": True,
    }
report = (
    "cache-integrity-q6.json"
    if any(p.suffix == ".sdot" for p in files)
    else "cache-integrity.json"
)
(ROOT / "results/efficiency" / report).write_text(json.dumps(result, indent=2) + "\n")
