# Bonfyre FPQ Qwen 0.5B benchmark evidence

Public evidence pack for a bounded FPQ compatibility benchmark on `Qwen/Qwen2.5-0.5B`.

## Current full-split evidence (2026-08-12)

The current evaluator scores the complete WikiText-2 raw test split with exact token-ID boundaries and counts each loss token once. Both rows below use the identical 299,078-token stream (`input_token_ids_sha256=8ffcee84dd4b684ec631cb52845e18c9c181ce6fdb8b26d65a4ffdc3d35fbda3`), 512-token windows, and 256-token stride.

| Method | PPL | Degradation | Scored tokens |
| --- | ---: | ---: | ---: |
| FP32 | 13.8911 | 0.00% | 299,077 |
| HQQ 3-bit, group 64, axis 1 | 29.2934 | +110.88% | 299,077 |

No full-split FPQ result is claimed. The historical v8 rerunner is not present in the current Bonfyre source tree, and the current native v9 reconstruction path failed an integrity precheck by reporting cosine `1.000515` for the first reconstructed tensor. That mathematically invalid result was rejected; no v9 perplexity result was produced or published.

## Historical 994-token record

The table below is retained as a historical, content-addressed record, not current comparative evidence. It must not be used to claim full-split FPQ quality or a general advantage over HQQ.

All rows use the same 994-token WikiText-2 slice and 3-bit mode. Lower perplexity is better.

| Method | Baseline PPL | Quantized PPL | Degradation | Average cosine | Worst cosine |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP32 | 14.2033 | 14.2033 | 0.00% | 1.000000 | 1.000000 |
| FPQ v8 RLF | 14.2033 | 14.4829 | +1.97% | 0.999783 | 0.999588 |
| HQQ 3-bit, group 64, axis 1 | 14.2019 | 32.3814 | +128.01% | — | — |
| FPQ v4 COORD | 14.2033 | 35.5890 | +150.57% | 0.982761 | 0.982327 |

![Qwen comparison](artifacts/qwen_comparison.png)

This historical record supports only the statement that the recorded receipt contained these values on its 994-token slice. The missing current v8 rerunner prevents promotion of the FPQ row to reproducible full-split evidence. It does **not** establish a general frontier, a full-split advantage, or a packed 3.0-bits-per-weight result.

## HQQ comparator audit (2026-08-11)

The HQQ result was sanity-checked in a clean clone with the pinned package versions in `requirements.txt` in two independent ways:

- the recorded 3-bit/group-64/axis-1 configuration generated coherent greedy text from the fixed prompt `The purpose of reliable AI evaluation is`, while its rerun PPL moved from `16.2280` to `36.9673` (`+127.80%`);
- the 4-bit/group-64/axis-1 control generated coherent text and moved PPL from `16.2280` to `17.5856` (`+8.37%`).

This supports the conclusion that the high 3-bit degradation is configuration-specific rather than a broken HQQ execution path. The subsequent exact-token full-split result above supersedes the character-bounded HQQ headline. It remains separate from the historical FPQ row because no current v8 full-split rerun exists.

## Evidence and verification

- Machine-readable results: [`artifacts/qwen_comparison.csv`](artifacts/qwen_comparison.csv)
- Raw FPQ v8 receipt: [`receipts/qwen_ppl_v8_bits3.txt`](receipts/qwen_ppl_v8_bits3.txt)
- Raw FPQ v4 receipt: [`receipts/qwen_ppl_v4_bits3.txt`](receipts/qwen_ppl_v4_bits3.txt)
- Raw HQQ receipt: [`receipts/qwen_hqq_bits3_g64_axis1_cpu.txt`](receipts/qwen_hqq_bits3_g64_axis1_cpu.txt)
- HQQ 3-bit audit receipt: [`receipts/qwen_hqq_bits3_g64_axis1_cpu_audit.txt`](receipts/qwen_hqq_bits3_g64_axis1_cpu_audit.txt) (`a35da9af017f4c0005dd09ddc08b81eb89f628ce8c3eaa09eb4618e3ad9843fe`)
- HQQ 4-bit control receipt: [`receipts/qwen_hqq_bits4_g64_axis1_cpu_audit.txt`](receipts/qwen_hqq_bits4_g64_axis1_cpu_audit.txt) (`bd1f7b76e4bce35fb1edf96eddf198d12fb25299aabb44b8e62fa96763c2406c`)
- Full-split FP32 receipt: [`receipts/qwen_fp32_wikitext2_full_exact.json`](receipts/qwen_fp32_wikitext2_full_exact.json) (`095b92e4e01ddcb4e98da4e500feb0ced5495386cd4ef978bd13db58a9701ab0`)
- Full-split HQQ 3-bit receipt: [`receipts/qwen_hqq_bits3_g64_axis1_wikitext2_full_exact.json`](receipts/qwen_hqq_bits3_g64_axis1_wikitext2_full_exact.json) (`c885c5cce9e8e36cf02257ea461da83669b92041f3bb073c7024720dc442dc23`)
- Exact-token full-split evaluator: [`scripts/full_split_perplexity.py`](scripts/full_split_perplexity.py)
- Method and limitations: [`METHODOLOGY.md`](METHODOLOGY.md)

Verify that the public receipts match the published checksums and result table:

```bash
python3 scripts/verify_receipts.py
```

Re-run the exact-token full-split baseline and HQQ comparator:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/full_split_perplexity.py --model Qwen/Qwen2.5-0.5B --label fp32 --device mps --max-length 512 --stride 256 --output receipts/qwen_fp32_wikitext2_full_exact.json
python scripts/full_split_perplexity.py --model Qwen/Qwen2.5-0.5B --label hqq-3bit-g64-axis1 --device mps --max-length 512 --stride 256 --hqq-bits 3 --hqq-group-size 64 --hqq-axis 1 --output receipts/qwen_hqq_bits3_g64_axis1_wikitext2_full_exact.json
```

Model and dataset downloads are subject to their upstream licenses and require substantial memory and runtime.

## $7,500 single-model compatibility conversion pilot

One model, one deployment target, one bounded conversion:

- adapt and run the FPQ compatibility path for one openly licensed transformer model up to 1B parameters;
- measure FP32 and converted perplexity on one agreed public corpus slice;
- report tensor coverage, average/worst cosine, realized storage rate, peak memory, and decode throughput;
- deliver a reproducible evidence pack and a go/no-go compatibility report;
- fixed price: **$7,500 USD**; target delivery: 10 business days after model, target, and acceptance criteria are agreed.

The pilot excludes training, fine-tuning, proprietary model weights, production hosting, and claims beyond the measured configuration. Start with the [compatibility-pilot intake](https://github.com/Nickgonzales76017/bonfyre-fpq-benchmark/issues/new?template=fpq-compatibility-pilot.yml).

## $1,750 edge deployment evidence diagnostic

For edge and embedded teams that need response data before funding a full conversion, one openly licensed model and one named device/runtime target:

- reproduce the current FP32 baseline on one agreed public corpus slice;
- run one bounded conversion attempt against the target's documented import/runtime boundary;
- measure tensor coverage, realized storage rate, peak host memory, and one target-relevant latency or throughput metric when the target exposes it;
- separate converter, importer, operator, memory, and unsupported-capability failures;
- deliver a checksummed evidence bundle and a concise go/no-go report with the next smallest engineering step;
- fixed price: **$1,750 USD**; target delivery: 5 business days after model, target, fixture, and acceptance criteria are agreed.

This diagnostic excludes firmware work, board procurement, production integration, training/fine-tuning, proprietary weights, and claims about unmeasured hardware. Start with the [edge deployment diagnostic intake](https://github.com/Nickgonzales76017/bonfyre-fpq-benchmark/issues/new?template=edge-deployment-diagnostic.yml). Do not post private models, traces, or device credentials publicly.

## License

Scripts and documentation in this repository are MIT licensed. Model weights and datasets are not redistributed.
