"""Decode the captured release continuations for a single long-context retrieval diagnostic."""

import json
import re

from context import command, request, session
from mac_matrix import MODEL_PREFIX, OUT
from research import CACHE, save


def main():
    decision = json.loads((OUT / "prefill-decision.json").read_text())
    directory = OUT / ("final-matrix" if decision["accept"] else "matrix")
    rows = [
        json.loads(p.read_text())
        for p in directory.glob("*.json")
        if p.name != "environment.json"
    ]
    results = []
    for q in sorted({r["quant"] for r in rows}):
        cfg = {
            "device": "cpu",
            "model": str(CACHE / "models" / (MODEL_PREFIX + q + ".gguf")),
            "context": 128,
            "threads": 4,
            "mtp_active": False,
            "projector": None,
        }
        with session(command(cfg)) as path:
            for r in sorted(
                (r for r in rows if r["quant"] == q and r["exact"]),
                key=lambda v: (v["context"], v["device"]),
            ):
                reply = request(
                    path, "/detokenize", {"tokens": r["runs"]["project"]["ids"]}
                )["content"]
                results.append(
                    {
                        "quant": q,
                        "context": r["context"],
                        "device": r["device"],
                        "text": reply,
                        "contains_expected_code": bool(
                            re.search(r"\bCEDAR\s*-\s*417\b", reply, re.IGNORECASE)
                        ),
                    }
                )
    save(OUT / "retrieval.json", results)


if __name__ == "__main__":
    main()
