# v0.01 comparison plan

## What counts as a win?

Measure the installed, one-buffer M4 worker versus stock Uzu on identical Mirai Qwen3.5-4B-S weights. The primary outcome is time to complete the same request. Report paired percent time saved, win count, count reaching 10%, and 95% bootstrap intervals over questions and blocks. A consistent 10% lead on this workload requires both lower bounds above 10% and a majority saving at least 10%. The existing [longer study](../uzu-early/README.md) remains a separate experiment. Do not tune or promote from this checkpoint.

Stock MLX-LM and llama.cpp rejected the original Mirai file in direct load checks. Compare four alternatives for the same base Qwen3.5-4B and label them by format. No cross-quant speed difference establishes a faster engine, equivalent quality, or a superior quantizer.

## Setup

Repeat the [previous 30 OpenAssistant prompts](../uzu-early/sources.json) in manifest order. This time each has a 128-token budget, with natural stops. Count every request. Use six blocks of five and rotate six configurations by a balanced Latin square. Load one configuration at a time, wait for exit, and log the power setting at each launch. Keep the first eight-token warm-up outside the timed results. Use greedy decoding, the same raw non-thinking template, no shared history, and batch one. Match reference input IDs on every full request where observable, otherwise require matching counts. Record text hashes and trailing-whitespace-normalized hashes.

The four workers use three interfaces. Uzu uses its stock chat server, llama.cpp its stock completion server, and MLX-LM and our worker use the same thin loopback HTTP adapter. Time through receipt of the complete JSON response. Report the backend first-token clock (prompt time in llama.cpp, rounded log clock in Uzu, measured in-process for both adapters) and a separate one-token HTTP probe per question. Neither is time to first visible streamed text. Estimate sustained decode from (returned token count − 1) / (full time − backend first-token time), excluding counts below two. Keep any early stops in the full-request summary and report full-length subsets. Uzu and llama.cpp can count a stop token where the other workers omit it. Record the model process physical footprint after each reply. This excludes the common Node harness. Report decimal GB.

Run [12 literal answer checks](checks.json), two per block, scored by exact trimmed string with a 16-token budget. The smoke run included the first two checks. These are simple formatting and correctness probes, not a model quality benchmark. Publish the responses. No rejection of poor outputs or slow runs.
