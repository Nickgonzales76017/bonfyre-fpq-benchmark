# Methodology and limitations

## Current full-split evaluation configuration

- Model: `Qwen/Qwen2.5-0.5B`
- Dataset: complete WikiText-2 raw test split, fingerprint `7ccd6deaa4fc56e5`
- Exact input tokens: 299,078; scored next-token losses: 299,077
- Input token-ID SHA-256: `8ffcee84dd4b684ec631cb52845e18c9c181ce6fdb8b26d65a4ffdc3d35fbda3`
- Sliding window: maximum length 512, stride 256; overlapping context is masked so each loss token is counted once
- Baseline: FP32 PPL `13.891063425274867`
- HQQ 3-bit/group-64/axis-1: PPL `29.293370040774043` (`+110.87924764258577%`)

The evaluator tokenizes once, binds the exact token IDs by SHA-256, and uses the same stream and loss mask for both runs.

## Historical slice configuration

- Model: `Qwen/Qwen2.5-0.5B`
- Dataset: WikiText-2 raw test split
- Slice construction: non-empty lines joined; text truncated to `max_tokens * 4 = 4,000` characters
- Token count produced by the Qwen tokenizer: 994
- Sliding window: maximum length 512, stride 256
- Quantization mode: 3-bit
- FPQ tensors quantized: 169
- HQQ comparator: group size 64, axis 1, CPU, float32 compute

Perplexity was computed before and after in-memory weight conversion on the same text slice. FPQ receipts report tensor-level cosine statistics. HQQ was run through the upstream `hqq` Python package and replaced eligible linear layers with `HQQLinear`.

## Reproduction boundary

The public HQQ comparator, full-split evaluator, plot generator, CSV, raw receipts, and receipt verifier are included here. The historical FPQ engine/rerunner is not published in this evidence repository and is not present in the current Bonfyre source tree. FPQ receipts are content-addressed historical records only; their values cannot currently be reproduced on demand from this pack.

The current native v9 reconstruction path was also tested as a possible replacement. It reported cosine `1.000515` for its first reconstructed tensor, which is mathematically invalid, so the run was terminated before perplexity evaluation. The pack therefore publishes no full-split FPQ or v9 quality result.

## Limitations

- One model and one corpus; results should not be generalized to other models, datasets, bit widths, or hardware.
- The FPQ and HQQ baselines differ by 0.0014 PPL because they were produced in separate process runs.
- The HQQ run is one configuration, not an exhaustive HQQ tuning exercise.
- The 2026-08-11 HQQ audit adds a fixed-prompt greedy-generation coherence probe and a 4-bit/group-64/axis-1 control. Both generated coherent text; 3-bit degraded PPL by 127.80% while 4-bit degraded it by 8.37%. The audit's current pinned stack produced 1,504 tokens from the legacy character-bounded fixture, so these audit receipts validate the execution path but do not replace or numerically merge with the original 994-token comparison table.
- The 2026-08-12 exact-token result supersedes the short-slice HQQ headline. It does not validate the historical FPQ v8 row.
- No GPTQ, AWQ, QuIP#, or TurboQuant comparison is claimed.
- “3-bit mode” is a codec configuration, not proof of 3.0 packed bits per weight. The recorded native FPQ path has not yet demonstrated the headline packed rate.
- Decode throughput and peak-memory results are not part of this pack.
