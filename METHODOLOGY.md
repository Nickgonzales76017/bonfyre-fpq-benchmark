# Methodology and limitations

## Fixed evaluation configuration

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

The public HQQ comparator, plot generator, CSV, raw receipts, and receipt verifier are included here. The FPQ engine is not published in this evidence repository. FPQ receipts are content-addressed, and the operator can reproduce the same command on demand against the pinned private implementation used for the recorded run. The public receipt copies remove only the two-line Python warning that exposed the operator's local home-directory path; benchmark output is otherwise unchanged.

The public pack therefore provides independently checkable evidence integrity and an open comparator rerun, but it is not a public-source reproduction of the FPQ implementation.

## Limitations

- One model and one short corpus slice; results should not be generalized to other models, datasets, bit widths, or hardware.
- The FPQ and HQQ baselines differ by 0.0014 PPL because they were produced in separate process runs.
- The HQQ run is one configuration, not an exhaustive HQQ tuning exercise.
- The 2026-08-11 HQQ audit adds a fixed-prompt greedy-generation coherence probe and a 4-bit/group-64/axis-1 control. Both generated coherent text; 3-bit degraded PPL by 127.80% while 4-bit degraded it by 8.37%. The audit's current pinned stack produced 1,504 tokens from the legacy character-bounded fixture, so these audit receipts validate the execution path but do not replace or numerically merge with the original 994-token comparison table.
- No GPTQ, AWQ, QuIP#, or TurboQuant comparison is claimed.
- “3-bit mode” is a codec configuration, not proof of 3.0 packed bits per weight. The recorded native FPQ path has not yet demonstrated the headline packed rate.
- Decode throughput and peak-memory results are not part of this pack.
