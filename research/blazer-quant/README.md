# Blazer Quant

**Release policy** · Only v1 is eligible for publication. The experiments in `v2/`, `v3/` and `v4/` stay local, including their weights and benchmark material. These numbers track experiments. The next public release will be called **v2** once we can demonstrate a repeatable advantage on fresh held-out data against a matched baseline, verify the exact files and agree to release them.

**Question** — Can a mixed-precision GGUF finish more tasks correctly within a fixed time and memory allowance on a Mac? Start with existing ggml block formats and a Blazer allocation recipe. A custom encoding becomes worthwhile if we can show where the fastest compatible format wastes time or bytes.

**M4 follow-up** · [Qwen3.5 4B and Qwen4 35B](m4.md). On 4B, divergence from BF16 fell 26.4% against a same-size local control on one document. Paired chat time increased 5.1%. The newer [hardware-aware exporter](hardware/README.md) times the local GPU. The [35B Blazer derivative](qwen4/README.md) refits 120 expert matrices from the original BF16 decoder with codewords from Ora and Unsloth.

[![Fidelity on sixteen sections of one technical document](4b/fidelity.svg)](m4.md)

**First result** · [Qwen3.5 0.8B on M4](first/README.md) produced a real 541.83 MB Blazer GGUF. The [row scorer](score.cpp) and [allocator](recipe.mjs) changed the precision of 104 matrices compared to our Q4_K_M control. Blazer matched the larger Unsloth export on seven of twelve strict answer checks. Neither MoE caching nor superiority over competitors has been established.

[![Layer by layer allocation for Qwen3.5 0.8B](first/allocation.svg)](first/README.md)

## What the three publishers disclose

### Ora Computing

[Where the Bits Go](https://www.oracomputing.com/blog/where-the-bits-go) describes a search over weight matrices. The global constraint is file size. Measured model quality on calibration data guides the search. Two projections with the same job in different blocks can receive different formats. Ora also describes [training with quantization](https://www.oracomputing.com/blog/ora-qat) for other releases. Its [Muse Glimmer 1.5 card](https://huggingface.co/oracomputing/Muse-Glimmer-1.5-30B-Ora-GGUF) specifies post-training quantization. The exact search implementation and calibration corpus are undisclosed.

| Muse Glimmer 1.5 30B | File size | Average score retained vs original, reported by Ora |
|---|---:|---:|
| Ora 3.1 bpw | 10.74 GB | 100.1% |
| Unsloth UD-IQ2_XXS | 10.74 GB | 99.2% |
| Ora 2.5 bpw | 8.88 GB | 98.9% |

These eight-test averages divide each score by its full-precision counterpart. Treat 100.1% as noise. At equal size, Ora reports lower KL divergence at 0.050 versus 0.067, yet no clear overall task advantage. Single-turn and multi-turn tool results favor different files. The published speed tests used NVIDIA hardware. [Evaluation details](https://huggingface.co/oracomputing/Muse-Glimmer-1.5-30B-Ora-GGUF#benchmarks).

**What to borrow.** Check candidate changes inside the complete quantized model. Track task regressions separately, especially tool calls. Ora's [framework](https://www.oracomputing.com/framework) already targets hardware-dependent latency and memory, so hardware-aware search alone would be a weak novelty claim.

### Unsloth

[Dynamic 2](https://www.unsloth.ai/blog/dynamic-v2) introduced finer layer choices and more varied calibration inputs. The [Dynamic 3.1 description](https://unsloth.ai/docs/basics/dynamic-3.0-ggufs) emphasizes activation statistics collected on chat, agentic coding and multilingual data. It describes a post-training pipeline and held-out checks. An importance matrix estimates which input channels matter when approximating a matrix product. Overlap between calibration and evaluation can inflate results.

Check provenance per file. The [Muse release](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) identifies two conversions sourced from Meta's own quantization-aware training. Record whether each candidate starts from BF16 or a trained low-precision variant. Keep the original tokenizer and a frozen template for the controlled comparison.

**What to borrow.** Collect separate calibration, development and final evaluation sessions. Include long prefixes, edits, structured output, non-Latin text and expert usage across domains. Freeze the quantizer before evaluation.

### Mirai and Uzu

Uzu executes Mirai checkpoints. The [earlier M/L method](https://trymirai.com/blog/quantization) uses random block rotations to limit outliers, 4- or 8-bit integer codes and second-order rounding. Distillation uses teacher generations to recover accuracy. Regular integer layouts permit simpler decoding kernels. Mirai reports lookup-table congestion as a cost for some alternatives.

[Mirai Small 2.0 on Qwen4](https://huggingface.co/trymirai/Qwen4-35B-A3B-S) uses a different representation. A trellis encodes a sequence of weights with shared state. Closing the path avoids a separate start-state field. The authors describe 128 × 128 rotations, per-expert bit selection using full-model KL, distillation and a 4-bit n-gram table. The earlier [4B-S in our tests](../uzu/README.md) uses trellis coding too. Calling it ternary would imply three discrete weights, which misdescribes that checkpoint.

**What to borrow.** Measure real kernel time for each eligible layout. Include unpacking, activation rotation, intermediate buffers and conversion costs. Separate ordinary decode from draft verification. Compare Uzu as a complete runtime when the file format changes.

## What to build

The combination to test is **precision selection under an expert cache budget**. On this Mac, changing expert size also changes how many experts can stay resident, how much traffic misses generate and which Metal kernels can run. The [recorded routing replay](../blazer/v0.2.md#why-memory-changes-the-optimization) motivates testing this on hardware. It says nothing yet about which quant wins.

Related work includes [HAQ](https://arxiv.org/abs/1811.08886) on hardware-aware selection, [QTIP](https://arxiv.org/abs/2406.11235) on trellis coding, [MoEQuant](https://arxiv.org/abs/2505.03804) on calibration coverage and [MoPEQ](https://arxiv.org/abs/2509.02512) on per-expert precision. This is an engineering hypothesis, with no claim of inventing mixed precision.

### Implemented baseline

1. Open a floating-point GGUF and a ggml importance matrix as metadata. Sample 16 evenly spaced rows per eligible matrix and expert slice. Quantize and decode those rows through the same ggml codecs as the target backend. Work buffers scale with the row width. The source data stays on disk.
2. For each expert, compute the squared reconstruction error weighted by mean squared input activations and divide by weighted original weight energy. This diagonal approximation ignores correlations. Include all experts with observed counts. Reject a zero-count expert so missing coverage is visible.
3. Rank a candidate by 75% usage-weighted average error and 25% worst expert error. The split is an initial hypothesis to test against pure frequency weighting. The optional profile adds a penalty for measured microseconds. The default assigns no time penalty.
4. Select one type per tensor using dynamic programming. Discard combinations dominated in both size and score. This gives an exact minimum for the additive proxy under the specified **selected-matrix byte budget**. It cannot guarantee minimum model loss. The frontier can grow large. Test on a small checkpoint first.
5. Emit anchored rules for the pinned [llama.cpp quantizer](https://github.com/unslothai/llama.cpp/blob/963971fd8d6e3a8f3c9fb980c1f4a4aea3cf499a/tools/quantize/quantize.cpp). Stock GGUF stores the expert slices of a packed tensor under a single type. This version protects rare experts through scoring, without independently encoding each slice.

The shortlist includes calibrated block matrices with row widths divisible by 256, at least 32 rows and a matching importance entry. Missing matrices, embeddings and other excluded tensors use the base recipe. Always check final types and total on-disk bytes including alignment, metadata, output head, embeddings, any second shard and any draft head. The optional IQ codecs passed a synthetic row test. The separate 35B experiment refits existing packed IQ blocks.

### Offline checks

After the native backend is built, these commands need no model or GPU.

```sh
sh research/blazer-quant/build.sh
python3 research/blazer-quant/check.py
node research/blazer-quant/test.mjs
```

The synthetic case exercises a dense matrix, a paired expert tensor, Q3_K through Q6_K and missing calibration. A 13,824-byte allowance selected Q4_K in both tensors. A mock export checks every requested type and the total file budget. A wrong type, one missing byte or one byte over budget must fail. A separate fixture verifies that protecting a rare expert changes the selected mix and that a synthetic latency penalty can reverse that choice. These examples establish functional behavior only.

### Use the CLI

After building the scorer above and the pinned `llama-quantize` target, run the following from the checkout root. Use a Q4_K_M control exported from the same model. For a split source or control, give the first shard ending in `-00001-of-NNNNN.gguf`. Keep every sibling beside it. The importance matrix must be a single file. The exporter checks shard order, tensor bounds and duplicate names and writes a single output file. Only use the matching calibration file. Validate the provenance of all three files yourself. Tensor name checks alone cannot establish that two models came from the same source revision.

```sh
cmake --build .cache/native/build --target llama-quantize -j 4
result=$(./blazer quantize "$SOURCE" "$IMATRIX" "$CONTROL") &&
    ./blazer chat --model "$result"
```

The command writes to a fresh directory, reserves the sum of selected tensor bytes in the control, exports the candidate and checks the full file against the control size. On success it prints the path on stdout. Logs and intermediate files stay under `.cache/quant`. If the full file is too large, reduce the matrix budget with the lower-level workflow below.

### Reproduce on another model

Use a trusted, original floating GGUF and a matching GGUF imatrix with `.in_sum2` and `.counts` entries. Generate those from the same source revision. Start with Qwen3.5 0.8B to verify the workflow. Use a fresh working directory and set `SOURCE`, `IMATRIX` and `MATRIX_BYTES` explicitly.

```sh
set -eu
d=$(mktemp -d .cache/quant/trial-XXXXXX)
.cache/quant/score "${SOURCE:?}" "${IMATRIX:?}" > "$d/scores.txt"
node research/blazer-quant/recipe.mjs "$d/scores.txt" "${MATRIX_BYTES:?}" > "$d/types.txt"
cmake --build .cache/native/build --target llama-quantize -j 1
.cache/native/build/bin/llama-quantize --dry-run --imatrix "$IMATRIX" \
  --tensor-type-file "$d/types.txt" "$SOURCE" Q4_K_M
```

Verify that the source and imatrix names match, review coverage and adjust the selected-matrix budget. Then use the same arguments without `--dry-run`, with a new output path between the source and Q4_K_M. Avoid requantization. For split input to the low-level scorer, list all floating-point shards in order before the imatrix. Inventory and audit also accept ordered shards. Use `--iq` after the imatrix to include IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS and IQ3_S in the low-bit experiment. The high-level CLI still uses the Q3_K through Q6_K search.

After export, run `.cache/quant/score --audit "$d/types.txt" 10740000000 "$OUTPUT"` for the 10.74 GB experiment. Pass every output shard in order in place of `"$OUTPUT"` for a split file. The audit checks the generated overrides, tensor boundaries and total GGUF file bytes. Record the actual comparator byte count for a matched trial. Check hashes, auxiliary files and numerical quality separately.

A timing file is the optional third argument to `recipe.mjs`. It must cover every eligible name and type. The shape is `{"lossPerUs":0.000001,"us":{"blk.0.attn_q.weight":{"q4_K":7.5}}}` with illustrative values. Use measured, non-overlapping critical-path time per representative request. Repeat the allocation with zero penalty and several predeclared costs. The scorer's latency term is additive. Re-evaluate the entire recipe with recorded routes, changed slot sizes and then fresh live routing. The cache interaction is nonlinear.

## How to compare fairly

| Question | Candidates | Controls |
|---|---|---|
| Does Blazer allocate bits well? | Same original and imatrix, fixed Q4_K_M, upstream target-size selection, Blazer with and without tail and time terms | Same runner and full-file allowance. Audit every tensor override and output file. |
| Can it match the Muse leaders? | Original Muse Glimmer 1.5 30B, Ora 3.1, Unsloth UD-IQ2_XXS, Blazer | First target 10.74 GB. Separate 8.88 GB experiment. The local uncensored `thinker` is a different checkpoint. |
| Can it compete with all three? | [Original Qwen4](https://huggingface.co/Qwen/Qwen4-35B-A3B), [Ora](https://huggingface.co/oracomputing/Qwen4-35B-A3B-Ora-GGUF), [Unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF), [Mirai S](https://huggingface.co/trymirai/Qwen4-35B-A3B-S), Blazer | Check revision and tokenizer compatibility first. Separate GGUF comparisons from whole-runtime comparisons. Exclude the modified Heretic model from this test. |

Ora's [Qwen4 card](https://huggingface.co/oracomputing/Qwen4-35B-A3B-Ora-GGUF) lists 11.87 GB for the smaller first shard and 23.4 GB for the full download. Count the table for everyone. Report physical footprint, process RSS, pressure, swap, read counters and bytes per generated token separately. On the M4, test one runtime at a time, at both 4 and 8 GiB expert budgets where supported. Measure first text, follow-up time, full request time and sustained decode at 128, 256 and 512 tokens. Compare MTP separately.

Freeze the prompts, sampling, context, templates and quality criteria first. Track forced-token KL against the same floating teacher, retrieval, executable code tests in isolation, schema validity, multi-turn tool use and multilingual answers. Report paired uncertainty and failures. A release claim requires a reproducible advantage at matched quality and footprint, or a smaller footprint at matched quality and time. A faster model that fails the task loses. Scores from different publishers cannot establish this.
