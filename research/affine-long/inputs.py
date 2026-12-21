"""Exact-length human documentation prompts, tokenized without loading a model."""
from hashlib import sha256
import json
from pathlib import Path
from tokenizers import Tokenizer

out = Path(".cache/affine-long")
out.mkdir(exist_ok=True)
tok = Tokenizer.from_file(".cache/bench001/mlx4/tokenizer.json")
files = ["tools/server/README.md", "tools/server/README-dev.md", "tools/llama-bench/README.md",
         "tools/quantize/README.md", "tools/perplexity/README.md", "grammars/README.md",
         "tools/mtmd/README-dev.md", "examples/llama-eval/README.md", "tools/cli/README.md"]
docs = {f: (Path(".cache/llama-src") / f).read_text() for f in files}
source = "\n\n".join(docs.values()).replace("<|", "< |")
prefix = "<|im_start|>user\n"
question = ("\n\nFrom the server introduction, identify the HTTP and JSON libraries by name. "
            "Then explain the role of each in a paragraph.")
suffix = question + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
def digest(s):
    return sha256(s.encode()).hexdigest()

body = tok.encode(source, add_special_tokens=False)
manifest = {"documents": {f:digest(s) for f,s in docs.items()}, "prompts": {}}
for n in [128, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536]:
    k = n - len(tok.encode(prefix + suffix).ids)
    for i in range(8):
        block = source[:body.offsets[k-1][1]]
        prompt = prefix + block + suffix
        ids = tok.encode(prompt, add_special_tokens=False).ids
        if len(ids) == n:
            break
        k += n - len(ids)
    assert len(ids) == n and "httplib" in block and "nlohmann" in block
    key = digest(json.dumps(ids, separators=(",",":")))
    manifest["prompts"][n] = {"text":digest(prompt), "ids":key}
    (out/f"{n}.txt").write_text(block + question)
    (out/f"{n}.json").write_text(json.dumps(dict(prompt=prompt,limit=32),ensure_ascii=False))
(out/"sources.json").write_text(json.dumps(manifest,indent=2)+"\n")
