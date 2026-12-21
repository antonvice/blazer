"""Check MTP metadata and generation on real sharded and unsharded GGUFs."""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "engine"))
from launch import CACHE, inspect, model_shards

model = CACHE / "models/Qwen3.5-0.8B-Q4_K_M.gguf"
splitter = CACHE / "stock-build/bin/llama-gguf-split"
args = ["--device", "cpu", "--mtp", "on", "--tokens", "48", "--prompt", "What is 2 + 2?"]
with tempfile.TemporaryDirectory(dir=CACHE) as tmp:
    subprocess.run([splitter, "--split-max-tensors", "64", model, Path(tmp) / "qwen"], check=True)
    shards = model_shards(next(Path(tmp).glob("*-00001-of-*.gguf")))
    meta, original = inspect(shards), inspect([model])
    assert meta["mtp"] and not inspect(shards[:1])["mtp"]
    for field in ("architecture", "blocks", "mtp", "context_train", "formats"):
        assert meta[field] == original[field], field
    outputs = [
        subprocess.check_output([sys.executable, ROOT / "engine/launch.py", file, *args], text=True)
        for file in (model, shards[0])
    ]
    assert outputs[0].strip() and outputs[0] == outputs[1]
    stats = {
        "shards": len(shards),
        "tensors": sum(meta["formats"].values()),
        "mtp_detected": meta["mtp"],
        "identical_text": True,
        "text": outputs[0].strip(),
    }
(ROOT / "results/inference/shards.json").write_text(json.dumps(stats, indent=2) + "\n")
