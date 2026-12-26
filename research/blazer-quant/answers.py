"""Run the archived smoke questions through the public Blazer endpoint."""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, "experiments")
from mac_sessions import chat_reply, server

trial = Path(sys.argv[1])
base = Path(".cache/models")
four = (trial / "panel").exists() and (trial / "panel").read_text().strip() == "4b"
models = {
    "fixed": trial / "fixed.gguf",
    "blazer": trial / "blazer.gguf",
    "unsloth": base / ("Qwen3.5-4B-Q4_K_M.gguf" if four else "Qwen3.5-0.8B-UD-Q4_K_XL.gguf"),
    "bf16": base / ("Qwen3.5-4B-BF16.gguf" if four else "Qwen3.5-0.8B-BF16.gguf"),
}
rows = json.loads(Path("research/v0.01/answers.json").read_text())
for row in rows:
    row["responses"] = {}
for name, path in models.items():
    with tempfile.TemporaryDirectory() as tmp, server(Path(tmp), "blazer", model=path) as port:
        for row in rows:
            request = [{"role": "user", "content": row["question"]}]
            r = chat_reply(port, request, max_tokens=16, cache_prompt=False)
            row["responses"][name] = r["choices"][0]["message"]["content"].strip()
    print(name, sum(r["responses"][name] == r["expected"] for r in rows), "/", len(rows), flush=True)
    (trial / "answers.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n")
