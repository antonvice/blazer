# First Qwen mixture of experts on Apple M4

The native text CLI and the loopback server support Qwen3.5-35B-A3B. The optional [pinned Q3_K_M GGUF](https://huggingface.co/unsloth/Qwen3.5-35B-A3B-GGUF/blob/bc014a17be43adabd7066b7a86075ff935c6a4e2/Qwen3.5-35B-A3B-Q3_K_M.gguf) is 16,356,375,168 bytes. [Weights and backend revisions](../../engine/models.json) · [Recorded checks, digests, replies and timings](results.json)

The GGUF describes 40 decoder blocks. A router selects eight of 256 experts per token in each block. A separate shared feed-forward network of width 512 contributes through its own sigmoid gate. These numbers come from the GGUF. The selected experts vary with the token and layer. The file still contains every expert, so disk and memory requirements exceed those of a dense 3B model.

[Mojo](../../engine/graph.mojo) constructs the same hybrid decoder for dense and sparse Qwen3.5. The architecture-specific feed-forward node uses the pinned llama.cpp implementation of top-k selection, normalization, indexed projections and reduction. The shared expert uses the existing Mojo SwiGLU graph. No custom sparse kernel was needed. The Mirai worker is separate and remains a 4B-S experiment.

## Run

From the project root with the [Mac prerequisites](../../README.md#build-and-reproduce-on-the-mac), run the following commands one at a time. The 35B download is opt-in and excluded from the old bulk fetch.

```sh
./engine/build.sh --native
python3 engine/fetch.py --moe
./qwen run --model moe "Why do we see lightning before hearing thunder?" --tokens 128
./qwen run --model moe --cpu-moe "What is the capital of Japan?" --tokens 16
./qwen run --model moe --device cpu "Why does ice float?" --tokens 32
./qwen chat --model moe
./qwen serve --model moe --port 8080
```

Metal is the default. The hybrid flag asks the backend to place the routed expert weights on CPU. Both processors use the same physical RAM on this Mac. Loading the full checkpoint on Metal coincided with significant swap use with other work running. Close other large models before starting. Hybrid mode has a smoke check only. Its effect on peak footprint and throughput remains unmeasured.

## Verify

```sh
WITH_REFERENCE=1 ./engine/build.sh
./engine/build.sh --native
python3 engine/launch.py Qwen/Qwen3.5-35B-A3B --context 4096 --explain
bash research/moe/check.sh
node research/moe/smoke.mjs
python3 -m unittest discover -s experiments -p 'test_*.py'
```

The [probe driver](check.sh) checks which dynamic library was actually loaded and requires a trace from the sparse Mojo graph. It feeds the same 24-token ice-cube prompt and the stock continuation to each build. It checks every greedy decision and every logit against the matching stock device, plus the serialized partial recurrent state after prefill and at the last sampled step.

| Path | Greedy choices | FP32 logits compared | Recurrent snapshots |
|---|---:|---:|---|
| Metal | 32/32 | 7,946,240 | Steps 0 and 31 identical |
| CPU | 8/8 | 1,986,560 | Steps 0 and 7 identical |

All compared files matched byte for byte. This is evidence for the tested prompt on each device. It does not establish CPU versus GPU identity, quantization quality or parity at long context.

The [4096-context HTTP check](smoke.mjs) elicited OK and recalled locker 7419 from the supplied history, with 21 cached prompt tokens. A fresh 96-token answer about lightning ran at 10.72 decoded tokens/s according to backend timings. Rust compilation ran concurrently. Treat this as a smoke result. The Metal CLI and hybrid mode each answered Tokyo and the original 4B default returned 4 for two plus two.

The pinned checkpoint has no embedded MTP head. The advertised training context is 262,144 tokens. Only short text requests were exercised. Other model files, MoE vision, speculative decoding and long contexts remain unverified.
