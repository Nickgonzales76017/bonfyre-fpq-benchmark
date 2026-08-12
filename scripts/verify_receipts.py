#!/usr/bin/env python3
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXPECTED_HASHES = {
    "receipts/qwen_ppl_v8_bits3.txt": "eb1a9888a50976b8eed55a6588f21bd91892ff0732c6cee573c0c921003d1da0",
    "receipts/qwen_ppl_v4_bits3.txt": "2e6fad28169c5aa2f2ef8b977347a14affb339f7ca3ff1c1d7ce57c5338f937b",
    "receipts/qwen_hqq_bits3_g64_axis1_cpu.txt": "e8092a6115872c732c3b68729ba21bdba1b165c27f070050cd6dd7127a6dd00c",
    "artifacts/qwen_comparison.csv": "da676af21f21496cfb11999b3c381d1f749a6ab6aade38dbad2f3426ef07392e",
    "artifacts/qwen_comparison.png": "7b4b8e6fb632406b0a77760ffd8bdaddb16edd083c9636bd4136d194110b74d6",
    "receipts/qwen_fp32_wikitext2_full_exact.json": "095b92e4e01ddcb4e98da4e500feb0ced5495386cd4ef978bd13db58a9701ab0",
    "receipts/qwen_hqq_bits3_g64_axis1_wikitext2_full_exact.json": "c885c5cce9e8e36cf02257ea461da83669b92041f3bb073c7024720dc442dc23",
}
EXPECTED_ROWS = {
    "FP32": ("14.2033", "14.2033", "0.00"),
    "v8_RLF_3bit": ("14.2033", "14.4829", "1.97"),
    "v4_COORD_3bit": ("14.2033", "35.5890", "150.57"),
    "HQQ_3bit_g64_axis1": ("14.2019", "32.3814", "128.01"),
}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    for name, expected in EXPECTED_HASHES.items():
        actual = sha256(ROOT / name)
        if actual != expected:
            raise SystemExit(f"checksum mismatch: {name}: {actual}")

    with (ROOT / "artifacts/qwen_comparison.csv").open(newline="") as handle:
        rows = {row["method"]: row for row in csv.DictReader(handle)}
    for method, expected in EXPECTED_ROWS.items():
        row = rows[method]
        actual = (row["baseline_ppl"], row["quantized_ppl"], row["ppl_degradation_pct"])
        if actual != expected:
            raise SystemExit(f"result mismatch: {method}: {actual}")

    fp32 = json.loads((ROOT / "receipts/qwen_fp32_wikitext2_full_exact.json").read_text())
    hqq = json.loads((ROOT / "receipts/qwen_hqq_bits3_g64_axis1_wikitext2_full_exact.json").read_text())
    if fp32["input_token_ids_sha256"] != hqq["input_token_ids_sha256"]:
        raise SystemExit("full-split token digest mismatch")
    if fp32["loss_token_count"] != 299077 or hqq["loss_token_count"] != 299077:
        raise SystemExit("full-split loss-token count mismatch")
    degradation = (hqq["perplexity"] / fp32["perplexity"] - 1.0) * 100.0
    if abs(degradation - 110.87924764258577) > 1e-12:
        raise SystemExit(f"full-split degradation mismatch: {degradation}")
    print("verified: 7 artifact checksums, 4 historical rows, and exact-token full-split pair")


if __name__ == "__main__":
    main()
