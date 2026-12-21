"""Smoke-test the actual launcher, loopback browser assets and chat API."""

import gzip
import json
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

root = Path(__file__).resolve().parents[1]
launch = [sys.executable, str(root / "engine/launch.py")]
result = {}


def run(args):
    return subprocess.check_output(launch + args, text=True).strip()


result["alias"] = json.loads(run(["Qwen/Qwen3.5-0.8B", "--device", "cpu", "--explain"]))[
    "architecture"
]
result["image"] = run(
    [
        "--device",
        "MTL0",
        "--mtp",
        "off",
        "--image",
        str(root / ".cache/red.png"),
        "--prompt",
        "What color fills the image? Answer with one color word.",
        "--tokens",
        "32",
    ]
)
assert result["image"].strip(".").lower() == "red", result
for name, params in [
    ("missing-head", ["HuggingFaceTB/SmolLM2-135M-Instruct", "--mtp", "on", "--explain"]),
    ("bad-device", ["--device", "absent", "--explain"]),
    ("bad-context", ["--context", "9999999", "--explain"]),
]:
    proc = subprocess.run(launch + params, capture_output=True, text=True, check=False)
    assert proc.returncode != 0
    result[name] = proc.stderr.strip()
with socket.socket() as s:
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
base = f"http://127.0.0.1:{port}"
with (root / ".cache/ui-smoke.log").open("w") as log:
    proc = subprocess.Popen(
        launch + ["--serve", "--port", str(port), "--device", "cpu", "--mtp", "off"],
        stdout=log,
        stderr=log,
    )
    try:
        for _ in range(600):
            if proc.poll() is not None:
                raise ValueError(log.name)
            try:
                with urllib.request.urlopen(base + "/health", timeout=2) as response:
                    if json.load(response)["status"] == "ok":
                        break
            except OSError:
                time.sleep(0.1)
        else:
            raise ValueError("health timeout")
        with urllib.request.urlopen(
            urllib.request.Request(base, headers={"Accept-Encoding": "gzip"})
        ) as response:
            html = response.read()
            if response.getheader("Content-Encoding") == "gzip":
                html = gzip.decompress(html)
            assert b"<html" in html.lower()
            result["browser"] = response.status
        req = urllib.request.Request(
            base + "/v1/chat/completions",
            data=json.dumps(
                {
                    "messages": [
                        {"role": "user", "content": "What is 2 + 2? Reply with only the number."}
                    ],
                    "temperature": 0,
                    "max_tokens": 32,
                    "chat_template_kwargs": {"enable_thinking": False},
                }
            ).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=90) as resp:
            result["api"] = json.load(resp)["choices"][0]["message"]["content"]
            assert "4" in result["api"]
    finally:
        proc.terminate()
        proc.wait(timeout=10)
print(json.dumps(result, indent=2))
