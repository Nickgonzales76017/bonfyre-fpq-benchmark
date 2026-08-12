#!/usr/bin/env python3
"""Exact-token WikiText-2 test-split perplexity for Qwen-compatible models."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import torch
from datasets import load_dataset
from hqq.core.quantize import BaseQuantizeConfig
from hqq.models.hf.base import AutoHQQHFModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def full_test_tokens(tokenizer):
    dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    text = "\n\n".join(dataset["text"])
    input_ids = tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids
    token_bytes = input_ids.numpy().astype("<i8", copy=False).tobytes()
    return input_ids, hashlib.sha256(token_bytes).hexdigest(), dataset._fingerprint


def exact_perplexity(model, input_ids, max_length, stride, device):
    model.eval()
    sequence_length = input_ids.size(1)
    total_nll = 0.0
    total_loss_tokens = 0
    previous_end = 0

    with torch.no_grad():
        for begin in range(0, sequence_length, stride):
            end = min(begin + max_length, sequence_length)
            new_tokens = end - previous_end
            chunk = input_ids[:, begin:end].to(device)
            labels = chunk.clone()
            labels[:, :-new_tokens] = -100
            outputs = model(chunk, labels=labels)
            loss_tokens = int((labels[:, 1:] != -100).sum().item())
            total_nll += float(outputs.loss.item()) * loss_tokens
            total_loss_tokens += loss_tokens
            previous_end = end
            if end == sequence_length:
                break

    return math.exp(total_nll / total_loss_tokens), total_loss_tokens


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    parser.add_argument("--label", required=True)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--stride", type=int, default=256)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--hqq-bits", type=int, choices=[2, 3, 4])
    parser.add_argument("--hqq-group-size", type=int, default=64)
    parser.add_argument("--hqq-axis", type=int, default=1)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32)
    model.to(args.device)
    if args.hqq_bits:
        config = BaseQuantizeConfig(
            nbits=args.hqq_bits,
            group_size=args.hqq_group_size,
            axis=args.hqq_axis,
        )
        AutoHQQHFModel.quantize_model(
            model,
            quant_config=config,
            compute_dtype=torch.float32,
            device=args.device,
        )
    input_ids, token_sha256, dataset_fingerprint = full_test_tokens(tokenizer)
    perplexity, loss_tokens = exact_perplexity(
        model, input_ids, args.max_length, args.stride, args.device
    )
    result = {
        "schema": "bonfyre.fpq.full_split_perplexity.v1",
        "label": args.label,
        "model": args.model,
        "dataset": "wikitext/wikitext-2-raw-v1:test",
        "dataset_fingerprint": dataset_fingerprint,
        "input_token_count": int(input_ids.size(1)),
        "loss_token_count": loss_tokens,
        "input_token_ids_sha256": token_sha256,
        "max_length": args.max_length,
        "stride": args.stride,
        "perplexity": perplexity,
        "torch": torch.__version__,
        "hqq": (
            {
                "bits": args.hqq_bits,
                "group_size": args.hqq_group_size,
                "axis": args.hqq_axis,
            }
            if args.hqq_bits
            else None
        ),
    }
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
