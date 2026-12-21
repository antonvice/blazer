"""Exercise both prompt optimizations through the public CLI and HTTP API."""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from mac_sessions import post, server
from ngram_study import QUESTIONS
from prefix_study import DEFAULT, ROOT
from research import save


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=DEFAULT / "launcher.json")
    out = p.parse_args().output
    model = "Qwen/Qwen3.5-4B"
    launch = [sys.executable, str(ROOT / "engine/launch.py"), model]
    bad = subprocess.run(
        launch + ["--mtp", "on", "--prompt-lookup", "--explain"],
        capture_output=True,
        check=False,
        text=True,
    )
    assert bad.returncode != 0 and "one draft method" in bad.stderr
    args = [
        "--context",
        "256",
        "--input-tokens",
        "128",
        "--tokens",
        "16",
        "--device",
        "MTL0",
        "--attention",
        "on",
        "--prompt-lookup",
    ]
    profile = json.loads(
        subprocess.check_output(launch + args + ["--calibrate"], text=True)
    )
    selected = json.loads(
        subprocess.check_output(launch + args + ["--explain"], text=True)
    )
    rows = json.loads(Path(profile["calibration_file"]).read_text())
    assert (
        selected["prompt_lookup"]
        and selected["measured_by_device"]["MTL0"]["prompt_lookup"]
        and not selected["mtp_active"]
    )
    assert all(x["parity"] for x in rows) and {r["prompt_lookup"] for r in rows} == {
        False,
        True,
    }
    assert selected["measured_by_device"]["MTL0"]["accepted_draft_tokens"] > 0
    modes = {}
    with tempfile.TemporaryDirectory() as w:
        for lookup in (False, True):
            with server(
                Path(w),
                "MTL0",
                model=model,
                tokens=64,
                cache_prompt=True,
                prompt_lookup=lookup,
            ) as port:

                def tokenize(s):
                    status, reply = post(
                        port, "/tokenize", {"content": s, "add_special": False}
                    )
                    assert status == 200
                    return reply["tokens"]

                ids = tokenize(QUESTIONS["copy"])
                turns = []
                for count in (64, 16):
                    status, result = post(
                        port,
                        "/completion",
                        {
                            "prompt": ids,
                            "n_predict": count,
                            "return_tokens": True,
                            "temperature": 0,
                            "ignore_eos": True,
                        },
                    )
                    assert status == 200 and len(result["tokens"]) == count
                    turns.append(
                        {"ids": result["tokens"], "timings": result["timings"]}
                    )
                    if count == 64:
                        ids = (
                            ids
                            + result["tokens"]
                            + tokenize(
                                "\nRepeat the first seven words of the text.\nAnswer:"
                            )
                        )
                assert turns[1]["timings"]["cache_n"] > 0
                modes[str(lookup).lower()] = turns
    assert [r["ids"] for r in modes["true"]] == [r["ids"] for r in modes["false"]]
    assert modes["true"][0]["timings"].get("draft_n_accepted", 0) > 0
    out.parent.mkdir(parents=True, exist_ok=True)
    save(
        out,
        {
            "turns": modes,
            "calibrated": rows,
            "selected": selected["measured_by_device"],
            "mtp_conflict_rejected": True,
        },
    )


if __name__ == "__main__":
    main()
