# Qwen3.5-4B-S on Apple M4 · long replies

**Uzu won 28 of 30 complete requests on the corrected build.** We matched every sampled INT8 attention result and reduced startup time in a small paired test. Only one full reply matched Uzu byte for byte. Keep the new paths opt-in and the existing GGUF defaults unchanged.

[Reproduce](REPRODUCE.md) · [Final questions](final/sources.json) · [HTTP timings and response hashes](final/chats.jsonl) · [Release log](final/server.log) · [Statistics](final/stats.json) · [Kernel checks](evidence.json)

![Final comparison by token target](final/overview.png)

## What the Mac ran

The experimental engine uses Mojo GPU projections, a Metal attention implementation, and ARM SME for the feed-forward gate and up projections during prompt processing. The GPU expands QTIP codes once at startup. Warm generation reads the expanded signed weights two rows at a time. The measured command-line equivalent is below. It requires the [prepared model](../uzu/REPRODUCE.md).

```sh
LAB_UNPACK=1 LAB_KV8=1 LAB_SME=1 ./qwen mirai "What is the capital of France? Answer in one sentence." 12
```

The [smoke run](cli.txt) returned “The capital of France is Paris.” The [limit test](limits.json) generated two tokens after a 1,022-token prompt, rejected 1,023 plus two, rejected invalid generation limits and reproduced the original short answer afterward. These checks exercise a single greedy sequence on the M4. The 1,024-token limit includes the chat template. Omit `LAB_SME` for GPU-only projections. Omit all flags for the existing expanded path with floating-point attention. The normal GGUF server is separate.

Both engines used the same [converted checkpoint](../uzu/weights.sha256) derived from [Mirai Qwen3.5-4B-S](https://huggingface.co/trymirai/Qwen3.5-4B-S/tree/e7cb93ffb051446c1e5d540ba44dc77adb7537a6). Its weights use QTIP Gaussian trellis codes. Uzu used the unmodified [0.7.5 release](https://github.com/trymirai/uzu/releases/tag/0.7.5). The [binary manifest](final/binaries.sha256) pins both timed executables and the loaded kernels.

## What the timing means

Each engine received the same single-turn message through a warm, blocking loopback HTTP endpoint. Each arm ran once per question. Engine order alternated, with five starts per engine at each target. Both ran at temperature zero with thinking disabled. The vendor log reported zero cached input tokens. The lab endpoint wraps a resident worker with Node. Client time covers request through response body. First-token latency comes from each backend, rounded to 10 ms for Uzu. Decode speed divides the number of tokens after the first by client time after the first token, including HTTP overhead.

| Final set, 30 questions | Lab median | Uzu median | Lab wins | Median paired change, 95% interval |
|---|---:|---:|---:|---:|
| First token | 587 ms | 305 ms | 3 | +88.7% [73.3, 101.0] |
| Decode | 9.61 tok/s | 16.14 tok/s | 3 | −41.9% [−42.7, −38.3] |
| Full request | 33.16 s | 17.62 s | 2 | +72.6% [62.9, 75.9] |

Paired changes use the median of each question’s lab-to-Uzu ratio minus one. An interval resamples whole pairs 10,000 times with a fixed seed. It describes variation across these questions. It cannot capture all the noise on an active laptop. The one-minute load average sampled after each arm ranged from 1.07 to 9.65. The full-request penalty was 73.0% when we went first and 72.2% when Uzu went first. Lab GPU command-buffer intervals accounted for a median 97.1% of client time. This duration alone cannot establish GPU utilization or bandwidth.

The [OpenAssistant validation](https://huggingface.co/datasets/OpenAssistant/oasst1) prompts were human-authored, reviewed roots. The two fixed lists exclude the [solo](../solo/sources.json), [step](../step/fresh-sources.json) and [fusion](../fuse/sources.json) message IDs. All 76 selected texts including reserves have distinct hashes. “Unseen” refers to this experiment series. The model’s training exposure is unknown. The final 30 include eight languages, mostly Spanish and English. Inputs ranged from 23 to 123 tokens. Prompt counts agreed in every pair. That check alone cannot prove token ID equality. Only hashes and public source identifiers are archived.

Ten questions each requested 128, 256 and 512 generated tokens. Every response reached at least 128. Row 2135 produced 512 lab tokens and 493 Uzu tokens. Row 101 produced 346 and 324. We retained both. On the other 28 pairs, request time was still 72.0% longer at the paired median. The one identical reply took 12.76 s versus 8.02 s. Output differences limit claims about equivalent work or answer quality.

![All 30 decode comparisons and observed lengths](final/pairs.png)

### Two separately frozen builds

The [first set](sources.json) ran with direct INT8 attention, SME and CPU weight expansion. It also lost 28/30 requests. Both arms generated exactly 8,960 tokens across that set. Two answers matched. The [first report](stats.json) shows 6.17 versus 11.00 tok/s and a 70.0% paired request penalty. See the [first graph](overview.png), [pair chart](pairs.png) and [log](server.log). Load reached 103.2 during that run. The final set used 30 different prompts after the numerical fixes. We cannot attribute a difference between these sets to the code changes.

## Where parity holds

We traced a local build of the [pinned Uzu source](https://github.com/trymirai/uzu/tree/b5f88d15920063dbfc3230415877550fd22b37b2). The six calibration traces and the separate long trace each produced the same text hash as the release. Trace runs are excluded from timings.

* Matching the value accumulation order removed the previous layer-three discrepancies on guitar and sphere, from [13 and 8 to zero](replay.txt). Contiguous RMS reduction also matched every sampled boundary through layer three, including 3,145,728 FP32 recurrent state entries across both prompts. The [SME trace](hybrid-3.json) covered the same four layers on guitar.
* The [replay checker](../../experiments/trellis_attention_check.mm) takes Uzu’s QKVG tensor into our preparation kernel, compares signed Q/K/V codes and BF16 scales, then supplies the reference cache to isolate the attention operation. It uses the worker’s 32-token chunks. Matching CPU-rounded RoPE frequencies, fused multiply-add order and the materialization of FP32 means before the inverse rotation removed the remaining sampled differences.
* The [Metal implementation](../../experiments/trellis_attention.metal) handles short direct attention, scaled FP16 matrix attention for long prompts, and split-cache decode. Long prompts use the matrix path from the first chunk. The split count targets the tested 10-core M4. This does not establish correctness on other devices.
* The six calibration traces cover 184 direct, 32 matrix and 600 split calls across all eight attention layers. **Zero mismatches** across 18,825,216 codes, 73,536 scales and 12,550,144 output entries. A [512-token reply](final/extended.jsonl) on row 1753 added 280 sampled layer calls and 2,260,992 matching outputs. It includes both sides of the 32-key block transitions from positions 63/64 to 543/544 and extends to 546. It samples boundaries, leaving intervening positions and the 20-split ceiling unproven.
* [Whole-worker calibration](final.jsonl) matched three of six 16-token replies. Exact isolated attention under supplied inputs does not guarantee equal hidden states, logits or generated text in an independent run. The next parity check should compare the first differing decode step on identical forced tokens, including recurrent state, projection scaling and the final logits.

## What helped

![Loader and paired unpacking experiments](final/mojo.png)

* **One-time GPU unpacking** passed a [byte-for-byte CPU comparison](unpack.log) on all 4,204,789,760 expanded bytes. A [separate projection check](verified.json) matched ARM SDOT on 1,380,352 outputs in 129 matrices, with 516 scalar cross-checks. Four [fresh-process pairs](load.jsonl) after an excluded warmup gave median load times of 4.45 s on CPU and 2.63 s with Mojo. Mojo won 3/4 loads. The median within-pair reduction was 21.3%. Process launch through four output tokens won only 2/4. This measures a warm filesystem.
* **Direct GPU decompression** combines adjacent two-byte states and uses FP16 exponent bits to convert packed levels. It [won 4/6](pair.jsonl) against our previous four-row arithmetic kernel, a paired median saving of 8.6%. It lost all six to expanded weights. We retained expanded decode. Both variants implement the checkpoint’s trellis format, following the [Uzu weight decoder](https://github.com/trymirai/uzu/blob/0.7.5/crates/uzu-engine/src/backends/metal/kernel/matmul/gemm/common/quantized/trellis.h) and [license](../uzu/MIRAI-LICENSE.txt).
* **SME** computes real gate/up projections on signed 16-token tiles, including partial tails. It packs weights once, adds 1.41 GiB of host storage, and waits for the GPU quantizer before each CPU projection. [Eight reversed-order pairs](sme.jsonl) preserved the four greedy tokens. First-token time rose from 709 to 741 ms, winning 3/8. Full four-token time won 7/8, but most of the change was in decode where SME was inactive. Keep it experimental.
* Earlier [packed trials](mojo.jsonl) also lost to expanded weights. The stored code stream is 1.30 GB versus 4.20 GB expanded, but every direct kernel here also retains expanded weights for prefill. No end-to-end memory saving is established.

![First-token and packed decode controls](kernels.png)
