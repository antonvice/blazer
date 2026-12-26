# Blazer Quant · Qwen3.5 0.8B on Apple M4

We exported two GGUFs from the same pinned BF16 source with the same calibration. **Blazer changed 104 tensor types, stayed within the Q4_K_M file budget and answered one more question correctly.** The panel has only twelve items. This is a feasibility test for the quantizer. It does not establish a quality or speed lead.

![Blazer selects more Q5_K for attention gates and FFN up projections](allocation.svg)

| Checkpoint | Bytes, complete GGUF | Grammar text perplexity ↓ | Exact answers ↑ |
|---|---:|---:|---:|
| BF16 source | 1,557,662,880 | 9.2681 | 7/12 |
| Unsloth UD-Q4_K_XL | 572,984,736 | 9.3710 | 7/12 |
| **Blazer Quant** | **541,830,496** | **9.4144** | **7/12** |
| Local Q4_K_M | 541,904,224 | 9.6454 | 6/12 |

The local comparison changes only the precision recipe. The published [Unsloth checkpoint](https://huggingface.co/unsloth/Qwen3.5-0.8B-MTP-GGUF) has its own calibration and is 31.15 MB larger than Blazer. Its perplexity was slightly lower on this sample. The only changed exact answer between our two exports was the capital of France. Both made simple errors, including answering 17 when asked to subtract 5 from 12. Inspect [every answer](answers.json) and the [cumulative perplexities](ppl.txt).

## A second document

With the precision choices frozen, we compared each quant with BF16 on 16 chunks of the same [server manual](server.sha256), using the pinned `llama-perplexity` KL mode. The second half of each 256-token chunk contributed next-token predictions. These measurements describe one technical document. Nearby tokens are correlated.

| Export | Perplexity ↓ | Mean KL divergence ↓ | 99th percentile KL ↓ | Same top token as BF16 ↑ |
|---|---:|---:|---:|---:|
| Q4_K_M | 8.9829 | 0.03804 | 0.25689 | 91.98% |
| **Blazer Quant** | **8.7723** | **0.02504** | **0.15056** | 93.31% |
| Unsloth UD-Q4_K_XL | 8.8527 | 0.02579 | 0.15504 | **93.60%** |

Mean KL measures how much the whole next-token distribution changed. Blazer reduced it **34.2% relative to the local Q4_K_M control** on this text. Its difference from Unsloth is small compared with the uncertainty in the [tool output](kl.txt). Unsloth matched the most likely token slightly more often. The perplexity ranking between the two changes with the document. The strongest finding is that Blazer produced similar results here in **5.4% fewer bytes**. We have no matched Ora or Mirai measurement on this source.

## What changed

We passed the first eight 256-token chunks of the pinned backend CLI manual through llama-imatrix. The scored input contained 150 calibrated matrices in the 24 ordinary decoder blocks. The imatrix tool reported missing preceding-layer references for four attention projections in block 3. All four had positive activation counts, sufficient for this diagonal approximation. The MTP block was inactive and remained in the file.

The [Q4_K_M control](fixed.txt) assigned Q4_K to 126 of those matrices and Q6_K to 24. The [Blazer export](blazer.txt) assigned 63 to Q4_K, 75 to Q5_K and 12 to Q6_K. It kept all other 185 tensor types unchanged. The [150 exact rules](types.txt) matched the output inventory. Selected matrices used 307,347,456 of 307,421,184 bytes. The [sampled scores](scores.txt) used 16 rows per matrix and no timing penalty. This is a dense checkpoint. There is no rare-expert term to distinguish here.

We measured perplexity on the first eight 256-token chunks of the separate grammar manual. The pinned perplexity tool scores the latter half of each chunk. The short questions are the existing smoke suite, with greedy sampling, thinking disabled, a 16-token cap and exact match after trimming. Each file ran separately using the same local backend. A separate embedding service remained open. No speed results are inferred from this run.

## Reproduce

From the checkout root with the [native build](../../../README.md#build-and-reproduce-on-the-mac), use the 0.8B BF16 and UD-Q4_K_XL files from the [pinned registry](../../../engine/models.json). The command below to download all text variants is optional if those two are already present.

```sh
python3 engine/fetch.py --all-quants
cmake --build .cache/native/build --target llama-quantize llama-imatrix llama-perplexity -j 4
sh research/blazer-quant/build.sh
shasum -a 256 -c research/blazer-quant/first/inputs.sha256
shasum -a 256 -c research/blazer-quant/first/server.sha256
sh research/blazer-quant/trial.sh
# Set TRIAL to the directory printed on the first line.
python3 research/blazer-quant/answers.py "${TRIAL:?}"
sh research/blazer-quant/divergence.sh "$TRIAL"
./blazer run --model "$TRIAL/blazer.gguf" "Explain a solar eclipse in two sentences."
node research/blazer-quant/plot.mjs
```

Running `./blazer quantize` again with the same source, calibration file and control produced a **byte-identical GGUF** on this Mac. It returned 43 for 17 + 26 through the public CLI. The header inherits the Q4_K_M base preset. The tensor inventory records the actual mix of Q4_K, Q5_K and Q6_K.

The chart uses the archived inventories. The recorded hashes below identify the files in this test. Fresh runs can differ because the quantizer includes metadata and calibration may vary.

| Artifact | SHA-256 |
|---|---|
| Blazer Quant | `fc14775be7e4d98094fed813044f93834f7e8bb904f4b1b3a92a1b6b4a222a34` |
| Q4_K_M | `747d391c806bfceae0e8b08e83da7b4be6e61b6efd19dbe63aa0fc138ff46cc4` |
| Calibration | `9b4f6e2218408fc9ca052e2e2435b37796ee41dad99eb2057834a2a63fab4870` |
