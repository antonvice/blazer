# One-layer submission on the Apple M4

## Question and decision

Does committing the first transformer layer before encoding the other 31 layers help complete requests with the existing projection kernels? Compare the candidate with the previous installed worker and stock Uzu 0.7.5, using the same Mirai Qwen3.5-4B-S conversion. The [previous selection](../uzu-pulse/README.md) motivates a single candidate. Do not retune it, discard slow cases or replace early stops using these results.

Keep the [previous thresholds](../uzu-pulse/protocol.md). For a consistent 10% lead against stock, require at least 16 of the 30 paired complete requests to save at least 10%, both lower 95% bounds on median savings above 10%, and each output-cap median at least 10%. For a change to the default, require numerical replay parity, identical worker prompt and output IDs, majority wins and positive question-level lower bounds against both controls on all requests and equal-count subsets, and positive block-level lower bounds on both full comparisons. Keep the new schedule opt-in if this fails.

## Setup

Use the [fixed questions](sources.json) from the OpenAssistant train split. They must be human, reviewed, non-deleted root prompts. Exclude earlier research manifests by exact trimmed SHA-256 and message ID. Training overlap is unknown. Run 128, 256 and 512 output caps on ten different questions each. Allow natural stops. Use greedy non-thinking mode, one sequence and 1,024 total tokens. Verify worker token IDs, compare answer bytes by hash and report any differing lengths.

* Use the exact installed worker in its default layered mode for the control. The candidate enables only `LAB_SUBMIT_AFTER=1`. The previous experimental projections, scan and cross-request cache stay off. Use the same eight-row Mojo kernels for all matrix roles. Confirm the one-layer boundary, projection mode and number of split steps on every candidate request.
* Each of the six possible orders occurs in a block of two and a block of three questions. Start one process per engine per block. Wait for exit before loading the next engine. Use one eight-token warm-up, then complete timed replies, then separate one-token probes. There are 12 blocks and 36 launches.
* Primary timing starts just before the loopback HTTP request and ends after reading the entire response. Report per-question savings as 100 × (1 − candidate time / reference time). Take the median over paired requests. Use 10,000 deterministic resamples by question and separately by launch block. For throughput, report 100 × (candidate rate / reference rate − 1).
* Show backend timing estimates separately. Report actual GPU intervals, inter-buffer gaps and time outside GPU buffers for lab workers. Do not infer device utilization or memory bandwidth from these clocks.
* Keep development tests separate. Run the same rebuilt executable with zero, one and two layers before submission. Use the same six reused prompts in counterbalanced launch orders. Diagnose the schedule without changing the fresh benchmark.
