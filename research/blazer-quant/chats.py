"""Matched text requests through Blazer on Metal. Speed diagnostics, one process at a time."""
import argparse
import http.client
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from time import monotonic

sys.path.insert(0, "experiments")
from mac_sessions import server

panel = [
    ("warmup", 6, "Reply with OK."),
    ("extract", 24, "Receipt: A-331 received, B-904 on hold, C-510 cancelled. Return only the ID on hold."),
    ("planning", 64, "My flight is delayed by six hours and I have my dog with me. Make a practical plan for the wait, including a contingency for an overnight delay."),
    ("code", 64, "Review this Python function for correctness and performance. Explain what breaks and suggest tests.\n\ndef distinct(items):\n    return list(set(items))  # keep the first occurrence of each item in order"),
    ("rewrite", 64, "Rewrite this in a warm and professional tone, then explain why each change matters. 'You missed the deadline, now we have to redo our whole schedule. Send an update today.'"),
]


def measure(port, item):
    name, cap, question = item
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=300)
    messages = question if isinstance(question, list) else [dict(role="user", content=question)]
    body = json.dumps(dict(messages=messages, max_tokens=cap, temperature=0,
                           stream=True, cache_prompt=False, stream_options=dict(include_usage=True),
                           chat_template_kwargs=dict(enable_thinking=False)))
    start = monotonic()
    conn.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
    response = conn.getresponse()
    if response.status != 200:
        raise ValueError(response.read())
    text, first, usage = "", None, {}
    for line in response:
        if not line.startswith(b"data: "):
            continue
        if line.strip() == b"data: [DONE]":
            break
        data = json.loads(line[6:])
        if data.get("usage"):
            usage = data["usage"]
        if data.get("choices"):
            part = data["choices"][0]["delta"].get("content")
            if part:
                last = monotonic()
                first = first or last
                text += part
    else:
        raise RuntimeError("Incomplete response")
    elapsed = monotonic() - start
    conn.close()
    assert text and usage["prompt_tokens_details"]["cached_tokens"] == 0
    n = usage["completion_tokens"]
    return dict(name=name, cap=cap, prompt=usage["prompt_tokens"], generated=n, answer=text,
                first_s=first-start, seconds=elapsed, tps=(n-1)/(last-first) if first < last else None)


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("folder", type=Path)
    args.add_argument("models", nargs="+", type=Path)
    opts = args.parse_args()
    opts.folder.mkdir(parents=True, exist_ok=False)
    for i, model in enumerate(opts.models):
        assert subprocess.check_output(["sysctl", "-n", "kern.memorystatus_vm_pressure_level"]).strip() == b"1"
        moe = model.name.startswith("Qwen4-35B-")
        flags = ["--device", "metal"]
        if moe:
            flags += ["--moe-cache-mib", "6144", "--ssd-experts", "--expert-batch", "512",
                      "--prefetch-experts", "0", "--cache-type-k", "q8_0", "--cache-type-v", "q8_0"]
        print(i, model.name, flush=True)
        with tempfile.TemporaryDirectory() as tmp:
            with server(Path(tmp), "blazer", model=model, memory_mib=12288, context=4096, native_options=flags) as port:
                rows = []
                for item in panel:
                    row = measure(port, item)
                    print(row["name"], row["generated"], row["first_s"], row["tps"], flush=True)
                    rows.append(row)
                    assert subprocess.check_output(["sysctl", "-n", "kern.memorystatus_vm_pressure_level"]).strip() != b"4"
            log = (Path(tmp) / "blazer-False.log").read_text(errors="replace")
            report = dict(model=model.name, settings=flags, fit=next(s for s in log.splitlines() if "Blazer  ·  fitted" in s),
                          peak_mib=max(map(int, re.findall(r"(\d+) MiB process peak", log))), rows=rows)
            (opts.folder/f"{i}.json").write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n")
