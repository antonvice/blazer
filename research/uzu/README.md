# Mirai Qwen3.5-4B-S on Apple M4

**Uzu won 18 of 24 paired timings against our selected Mojo projection.** The two engines returned the same bytes in eight pairs, and Uzu won seven of those. No chat saw our GPU path win in both orders in either block. Keep the Mirai backend experimental.

[Reproduce](REPRODUCE.md) · [M4 architecture and kernel notes](M4.md) · [Summary](summary.json) · [First block](chats.jsonl) · [Repeat](repeat.jsonl) · [Server log](server.log)

## Which model and runtime

The smallest 4B in [Mirai's Qwen3.5 collection](https://huggingface.co/collections/trymirai/qwen35) is [4B-S](https://huggingface.co/trymirai/Qwen3.5-4B-S/blob/e7cb93ffb051446c1e5d540ba44dc77adb7537a6/README.md). It uses QTIP trellis codes at about 2.5 bits per weight. A ternary model would restrict each weight to three values. [Mirai's launch blog](https://trymirai.com/blog/quantization) reports other variants and hardware. Those numbers do not serve as this baseline.

We used the official [0.7.5 binary](https://github.com/trymirai/uzu/releases/tag/0.7.5) on macOS 26.6.2. The [0.7.15 source inspected](https://github.com/trymirai/uzu/blob/99337c682ea92bcbea8e8f7c216339d7204e8cba/crates/uzu-engine/build/metal/toolchain.rs) targets Metal 4.1 and macOS 27. The new model config failed to deserialize in 0.7.5. After pinning [the earlier manifest](model.json), the runtime still [rejected](unsupported.log) the rotated tied embedding.

The [adapter](../../experiments/uzu_table.cpp) splits input lookup from output projection, appends a 1,271,398,400-byte BF16 input table derived by inverse rotation and preserves the original quantized readout. The [payload check](payload.json) verifies the original byte range and all 693 tensor descriptors under the new naming. Both engines used the same [derived files](weights.sha256). This measures the compatibility setup. Native tied embeddings, current Uzu, vision, MTP and long responses remain untested here.

## How we measured

We tested the same six real [OpenAssistant validation chats](../fuse/sources.json) used in the earlier fusion study, held apart from three calibration questions. Each block rotates engine order and reverses it in the second pass. The two blocks repeat the same six chats. All 84 timed requests produced 16 tokens at temperature zero, thinking disabled, one at a time, with warmed engines and fresh prompt processing. Uzu logged zero cached tokens. Input lengths agreed for each chat. Uzu did not expose the actual token IDs through this interface.

The primary clock covers the entire blocking HTTP exchange on loopback, including client and server overhead. Uzu runs its own server. Our [driver](../../experiments/trellis_compare.mjs) wraps a persistent native worker in a minimal Node HTTP endpoint. The graph invokes our [Mojo Qwen block](../../engine/graph.mojo). The 32 layers, prompt tiles, attention, recurrent updates, vocabulary head and greedy token selection run locally with the Mirai parameters. The pinned GGUF is opened in vocabulary-only mode. No Python or MAX runtime is used for inference.

| Block | Path | Median request | Median backend TTFT | Wins vs Uzu | Same bytes | Wins on same bytes |
|---|---|---:|---:|---:|---:|---:|
| First | Uzu | 4.12 s | 1.08 s | — | — | — |
| First | Mojo expanded | 5.96 s | 2.20 s | 3/12 | 4/12 | 1/4 |
| First | ARM SDOT | 5.91 s | 2.05 s | 2/12 | 6/12 | 1/6 |
| Repeat | Uzu | 4.04 s | 0.77 s | — | — | — |
| Repeat | Mojo expanded | 3.81 s | 1.62 s | 3/12 | 4/12 | 0/4 |
| Repeat | ARM SDOT | 5.01 s | 1.18 s | 3/12 | 6/12 | 0/6 |
| Repeat | Mojo packed lookup | 9.94 s | 1.68 s | 1/12 | 4/12 | 0/4 |

The repeat's lower standalone Mojo median hides losses on nine paired requests. Averaging both orders per chat and then taking the median relative time penalty gives **41.9% longer** in the first block and **3.1% longer** in the repeat. The repeat's descriptive 95% chat bootstrap ranges from 25.4% shorter to 87.6% longer. Six chats give a weak estimate. The median one-minute host load dropped from 70.9 to 5.5. The same engines varied substantially even on the same prompts.

TTFT comes from rounded Uzu server logs and the local worker's first-token clock. The clocks have different boundaries. The raw rate field divides 15 tokens by client time remaining after that backend TTFT. It includes extra overhead. We do not claim a decode win from it. The repeat suggests inspecting prompt processing first. The previous [llama.cpp and MAX trials](../fuse/REPORT.md) use other weight formats, so their results stay separate.

![Repeat comparing four paths](repeat.png)

![Initial comparison](chats.png)

## Trial ledger

1. Excluded an initial calibration attempt with a missing output-head launch in the CPU control. Fixed it before scoring and required a known Paris answer. The CPU path processes multi-token prompt tiles on Metal and switches to ARM for individual tokens.
2. [Fifteen screen requests](screen.jsonl) agreed on generated token IDs for all five layouts on each prompt. The [frozen selection](choice.json) chose two aligned rows at a median 2.76 tokens/s after first token. Four rows achieved 2.30, one row 2.20 and one aligned row 2.15. This small tuning sample justifies a candidate, with no production promotion.
3. Verify every row of all 129 matrices on one deterministic signed vector per shape. [All three Mojo kernels and SDOT agreed](check-all.json) on 1,380,352 outputs with unit scales and zero offset. The first four outputs per matrix also matched scalar int64. This isolates integer dot products. The paths share a codebook definition. Full logits, tokenizer parity and recurrent state versus Uzu remain unverified.
4. In the repeat, the packed GPU lookup matched our expanded text on all 12 pairs. Its direct tape reads reduced the logical projection footprint from 4.20 GB to 1.30 GB while increasing latency. Keep both packed variants opt-in for research.
5. In a separate [18-request worker comparison](paired.jsonl) we also tried arithmetic reconstruction in Mojo. The same three calibration prompts produced identical token sequences across modes and orders. Median time for ten tokens was 1.53 seconds expanded, 4.89 seconds via lookup and 4.52 seconds via arithmetic. Expanded won every pair against each compressed path. Reconstructing four bytes per state saves weight storage, but the extra work and one-row kernel did not pay off here. The arithmetic mode was screened locally only.

![Three Mojo projection strategies](paired.png)

## Run locally

After [setup](REPRODUCE.md), `./qwen mirai "What is the capital of France? Answer in one sentence." 10` produced [this answer](cli.txt). This experimental command is single-sequence, text-only, greedy and limited to 512 tokens including the answer. It defaults to two-row expanded Mojo projection and a 32-token answer. The normal GGUF command and server are unchanged. Initialization includes expanding weight levels. Cold startup varied across runs.

The original model is Apache-2.0. The implementation follows [Mirai's MIT-licensed code](MIRAI-LICENSE.txt) for the trellis format and recurrent equations. The project stores weights and vendor binaries only in the local cache.
