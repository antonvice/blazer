# M4 follow-up and long chat trial

The candidate is frozen before scoring the 30 new conversations. The calibration runs select the four-row vector store. No tuning on the 30 prompts, dropping slow requests or replacing early stops.

## Conditions

- Run on this 32 GiB Apple M4 with the pinned Mirai Qwen3.5-4B-S conversion and Uzu 0.7.5. Compare the previous installed worker in layered mode, the same layered scheduler with the new Mojo recurrent scan, and stock Uzu. Use greedy non-thinking requests. Disable cross-request caching. Only one model process may be running.
- Use [these questions](sources.json) from the local OpenAssistant training split. They passed the review filters and were checked against earlier question manifests by ID and text hash. They are new to this benchmark series to the extent the archived manifests establish. The model may have seen them during training.
- Six blocks of five questions cover all six launch orders. Each arm gets one warm-up, five full requests, then separate one-token probes. The ten questions per output cap use different prompts. A cap of 128, 256 or 512 permits earlier stops. Report how many reached at least 128 tokens in all arms.
- Match the worker prompt and generated token IDs and compare response text hashes to stock. Preserve per-response hashes and token counts. Direct API clock boundaries differ. Inspect rounded stock rates and one-token overhead alongside complete HTTP durations.
- Report the median of paired percentage savings, the number of wins and the number saving at least 10%. Use 10,000 bootstrap draws by question and separately by whole launch block. Only six blocks limit precision. Check equal-count and byte-identical subsets. A claim of consistent 10% savings requires a majority of the 30 clearing 10%, both lower confidence bounds above 10% and each cap median at least 10%.
- Promote the scan automatically only if complete paired requests demonstrably improve against the prior worker and stock on matching workloads, with parity intact. The stage profile is diagnostic. Generation uses identical one-token kernels, so variation during decode cannot be credited to the new prompt code.
- Score checkpoint reuse separately on the four fixed six-turn scripts. Run both worker orders, compare all token IDs and state fingerprints, count all 40 follow-ups including misses and distinguish the subset that recovered an older checkpoint. This is a deliberately targeted test of changing numerical modes.
