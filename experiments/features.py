"""Exercise actual speculative verification, multimodal input and the local API."""

import binascii
import json
import os
import struct
import sys
import time
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine"))
from launch import CACHE, ROOT, chat, command, request, session

DEST = ROOT / "results/inference"
PROMPTS = {
    "prose": "The three primary colors of light are",
    "code": "Write a Python function that checks whether a number is prime.\n\ndef is_prime(n):\n    ",
}


def png(path, color):
    def chunk(name, b):
        return (
            struct.pack(">I", len(b))
            + name
            + b
            + struct.pack(">I", binascii.crc32(name + b) & 0xFFFFFFFF)
        )

    size = 224
    pixels = (b"\0" + bytes(color) * size) * size
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">2I5B", size, size, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(pixels))
        + chunk(b"IEND", b"")
    )


def variant_session(config, variant, packed=False):
    env = {**os.environ, "LAB_VARIANT": variant, "LAB_PACKED_Q4": str(int(packed))}
    cmd = command(config)
    if variant == "stock":
        env["DYLD_LIBRARY_PATH"] = str(CACHE / "stock-bin")
        cmd[0] = str(CACHE / "stock-bin/llama-server")
    return session(cmd, env)


def check_packed_mtp():
    checks = []
    for quant in ("Q4_K_M", "Q4_0", "Q8_0"):
        for device in ("cpu", "MTL0"):
            model = CACHE / f"models/Qwen3.5-0.8B-{quant}.gguf"
            config = {
                "device": device,
                "model": str(model),
                "context": 1024,
                "threads": 4,
                "mtp_active": True,
                "projector": None,
            }
            reference = None
            for variant in ("stock", "mojo"):
                with variant_session(config, variant, packed=True) as path:
                    r = request(
                        path,
                        "/completion",
                        {
                            "prompt": PROMPTS["code"],
                            "temperature": 0,
                            "ignore_eos": True,
                            "n_predict": 48,
                            "return_tokens": True,
                            "cache_prompt": False,
                        },
                    )
                    if len(r["tokens"]) != 48 or r["timings"].get("draft_n", 0) < 1:
                        raise RuntimeError(f"MTP failed on {quant} {device}")
                    if reference is None:
                        reference = r["tokens"]
                    if r["tokens"] != reference:
                        raise ValueError(f"packed MTP diverged on {quant} {device}")
                    checks.append(
                        {
                            "quant": quant,
                            "device": device,
                            "engine": variant,
                            "tokens": r["tokens"],
                            "draft": r["timings"]["draft_n"],
                            "accepted": r["timings"]["draft_n_accepted"],
                        }
                    )
    (DEST / "quant-mtp.json").write_text(json.dumps(checks, indent=2) + "\n")


def main():
    model = CACHE / "models/Qwen3.5-0.8B-Q4_K_M.gguf"
    DEST.mkdir(parents=True, exist_ok=True)
    rows = []
    vision = []
    for device in ("cpu", "MTL0"):
        for variant, mtp in (("stock", False), ("mojo", True), ("stock", True), ("mojo", False)):
            p = {
                "device": device,
                "model": str(model),
                "context": 1024,
                "threads": 4,
                "mtp_active": mtp,
                "projector": None,
            }
            with variant_session(p, variant) as path:
                request(
                    path,
                    "/completion",
                    {
                        "prompt": "Warm up this engine.",
                        "n_predict": 8,
                        "temperature": 0,
                        "cache_prompt": False,
                    },
                )
                for i in range(3):
                    for name, prompt in PROMPTS.items():
                        body = {
                            "prompt": prompt,
                            "n_predict": 128,
                            "temperature": 0,
                            "ignore_eos": True,
                            "cache_prompt": False,
                            "return_tokens": True,
                        }
                        data = request(path, "/completion", body)
                        t = data["timings"]
                        ids = data["tokens"]
                        assert len(ids) == 128 and t["predicted_n"] == 128
                        if mtp and t.get("draft_n", 0) <= 0:
                            raise RuntimeError("MTP requested but no drafts generated")
                        rows.append(
                            {
                                "device": device,
                                "engine": variant,
                                "mtp": mtp,
                                "trial": i,
                                "prompt": name,
                                "ids": ids,
                                "pp": t["prompt_per_second"],
                                "tg": t["predicted_per_second"],
                                "prompt_n": t["prompt_n"],
                                "draft": t.get("draft_n", 0),
                                "accepted": t.get("draft_n_accepted", 0),
                            }
                        )
                        (DEST / "speculative.tmp").write_text(
                            json.dumps(rows, separators=(",", ":")) + "\n"
                        )
                print(device, variant, "mtp", mtp, "passed", flush=True)
        for variant in ("stock", "mojo"):
            p = {
                "device": device,
                "model": str(model),
                "context": 1024,
                "threads": 4,
                "mtp_active": False,
                "projector": str(CACHE / "models/mmproj-F16.gguf"),
            }
            with variant_session(p, variant) as path:
                for name, color in (("red", (255, 0, 0)), ("blue", (0, 0, 255))):
                    fixture = CACHE / f"{name}.png"
                    png(fixture, color)
                    start = time.perf_counter()
                    data = chat(
                        path, "What color fills the image? Answer with one color word.", fixture, 64
                    )
                    wall_ms = 1000 * (time.perf_counter() - start)
                    answer = data["choices"][0]["message"]["content"]
                    if answer.strip().lower().strip(".") != name:
                        raise ValueError(f"expected {name}, received {answer!r}")
                    vision.append(
                        {
                            "device": device,
                            "engine": variant,
                            "expected": name,
                            "answer": answer,
                            "prompt_tokens": data["usage"]["prompt_tokens"],
                            "output_tokens": data["usage"]["completion_tokens"],
                            "request_ms": wall_ms,
                            "correct": name in answer.lower(),
                        }
                    )
                    (DEST / "vision.tmp").write_text(json.dumps(vision, indent=2) + "\n")
            print(device, variant, "vision", flush=True)
    references = {
        (r["device"], r["mtp"], r["trial"], r["prompt"]): r["ids"]
        for r in rows
        if r["engine"] == "stock"
    }
    if any(r["ids"] != references[r["device"], r["mtp"], r["trial"], r["prompt"]] for r in rows):
        raise ValueError("same-mode output differs from stock")
    check_packed_mtp()
    for name in ("speculative", "vision"):
        (DEST / f"{name}.tmp").replace(DEST / f"{name}.json")


if __name__ == "__main__":
    main()
