"""Cross-check native timings on live streaming HTTP, at default and long interactive Q4_K_M contexts."""

import hashlib
import http.client
import json
import os
import tempfile
import time
from pathlib import Path

from context import command, request, session
from mac_matrix import INTERACTIVE_SECONDS, OUT, corpus
from mac_sessions import post, server
from research import CACHE, REFERENCE, save


def run(work, device, n, reference, text):
    with server(work, device, context=n) as port:

        def tokens(s):
            status, row = post(
                port,
                "/tokenize",
                {"content": s, "add_special": False, "parse_special": False},
            )
            assert status == 200
            return row["tokens"]

        prefix = tokens("Project archive. The tracking code is CEDAR-417.\n")
        suffix = tokens(
            "\nQuestion: What was the tracking code given at the beginning?\nAnswer:"
        )
        body = tokens(text[: (n - 32) * 8].decode("utf8", "ignore"))
        ids = prefix + body[: n - 32 - len(prefix) - len(suffix)] + suffix
        import array

        digest = hashlib.sha256(array.array("i", ids).tobytes()).hexdigest()
        if digest != reference["input_sha256"]:
            raise ValueError("HTTP tokenizer disagrees with native corpus IDs")
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=600)
        payload = json.dumps(
            {
                "prompt": ids,
                "n_predict": 32,
                "ignore_eos": True,
                "temperature": 0,
                "cache_prompt": False,
                "return_tokens": True,
                "stream": True,
            }
        )
        start = time.perf_counter()
        try:
            conn.request(
                "POST", "/completion", payload, {"Content-Type": "application/json"}
            )
            r = conn.getresponse()
            if r.status != 200:
                raise ValueError(r.read(800))
            emitted = []
            first = None
            visible = None
            final = None
            for raw in r:
                if not raw.startswith(b"data: ") or raw.strip() == b"data: [DONE]":
                    continue
                e = json.loads(raw[6:])
                if e.get("tokens") and first is None:
                    first = time.perf_counter() - start
                if e.get("content") and visible is None:
                    visible = time.perf_counter() - start
                emitted.extend(e.get("tokens", []))
                if e.get("stop"):
                    final = e
            total = time.perf_counter() - start
        finally:
            conn.close()
        assert (
            first is not None
            and final
            and final["timings"]["predicted_n"] == 32
            and final["timings"]["prompt_n"] == len(ids)
        )
        row = {
            "device": device,
            "context": n,
            "input": len(ids),
            "output": 32,
            "http_ttft_s": first,
            "first_visible_text_s": visible,
            "http_total_s": total,
            "decode_tps": final["timings"]["predicted_per_second"],
            "ids": emitted,
            "same_native_ids": emitted == reference["ids"],
        }
        if not row["same_native_ids"]:
            # The native probe always takes argmax. HTTP can apply token masking
            # and server-specific sampling rules, so compare like with like.
            cfg = {
                "model": str(CACHE / "models/Qwen3.5-0.8B-Q4_K_M.gguf"),
                "device": device,
                "context": n,
                "threads": 4,
                "mtp_active": False,
                "projector": None,
                "flash_attention": "on",
                "prompt_batch_size": 512,
            }
            cmd = command(cfg)
            cmd[0] = str(REFERENCE / "llama-server")
            env = dict(
                os.environ, DYLD_LIBRARY_PATH=str(REFERENCE), LAB_VARIANT="stock"
            )
            with session(cmd, env) as path:
                body = dict(json.loads(payload), stream=False)
                baseline = request(path, "/completion", body)
            row["reference_server_ids"] = baseline["tokens"]
            row["same_reference_server_ids"] = emitted == baseline["tokens"]
        return row


if __name__ == "__main__":
    decision = json.loads((OUT / "prefill-decision.json").read_text())
    folder = OUT / ("final-matrix" if decision["accept"] else "matrix")
    text = corpus().read_bytes()
    checks = []
    with tempfile.TemporaryDirectory() as tmp:
        for device in ("cpu", "MTL0"):
            rows = [
                json.loads(f.read_text())
                for f in folder.glob("Q4_K_M-" + device + "-*.json")
            ]
            limit = max(
                r["context"]
                for r in rows
                if r["exact"] and r["runs"]["project"]["ttft_s"] <= INTERACTIVE_SECONDS
            )
            windows = {1024, limit}
            if device == "MTL0":
                windows.add(32768)
            for n in sorted(windows):
                ref = next(r["runs"]["project"] for r in rows if r["context"] == n)
                checks.append(run(Path(tmp), device, n, ref, text))
                save(OUT / "http-latency.json", checks)
                assert checks[-1].get("same_reference_server_ids", True), (
                    device,
                    n,
                    "release and reference servers produced different tokens",
                )
