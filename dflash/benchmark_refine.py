from __future__ import annotations

import argparse
import random

import numpy as np
from tqdm import tqdm

from . import benchmark as bm
from .model import DFlashDraftModel, dflash_generate, dflash_generate_refine


def _print_refine_summary(responses, block_size: int, refine_passes: int) -> None:
    baseline_tpot = np.mean([r[1].time_per_output_token for r in responses])
    refine_tpot = np.mean([r[block_size].time_per_output_token for r in responses])
    print(f"Baseline throughput:             {1 / baseline_tpot:.2f} tok/s")
    print(f"DFlash-refine throughput:       {1 / refine_tpot:.2f} tok/s")
    print(f"DFlash-refine speedup:          {baseline_tpot / refine_tpot:.2f}")
    print(f"Refine passes:                  {refine_passes}")

    mean_accept = np.mean([np.mean(r[block_size].acceptance_lengths) for r in responses])
    print(f"Average Acceptance length:      {mean_accept:.2f}")

    acceptance_lengths = []
    for r in responses:
        acceptance_lengths.extend(r[block_size].acceptance_lengths)
    histogram = [acceptance_lengths.count(b) / len(acceptance_lengths) for b in range(block_size + 1)]
    print(f"Acceptance length histogram:    {[f'{x * 100:.1f}%' for x in histogram]}")


def _run_transformers_refine(args: argparse.Namespace) -> None:
    import torch
    from torch import distributed as torch_dist
    from transformers import AutoModelForCausalLM, AutoTokenizer

    bm._check_transformers_model(args.model)

    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    bm._dist_init(torch_dist)
    torch.cuda.set_device(bm._dist_local_rank())
    device = torch.device(f"cuda:{bm._dist_local_rank()}")
    attn_impl = bm._get_transformers_attn_impl()

    target = AutoModelForCausalLM.from_pretrained(
        args.model, attn_implementation=attn_impl, dtype=torch.bfloat16,
    ).to(device).eval()

    draft_model = DFlashDraftModel.from_pretrained(
        args.draft_model, attn_implementation=attn_impl, dtype=torch.bfloat16,
    ).to(device).eval()

    block_size = args.block_size if args.block_size is not None else draft_model.block_size
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    dataset = bm.load_and_process_dataset(args.dataset)
    dataset = bm._limit_dataset(dataset, args.max_samples)

    responses = []
    indices = range(bm._dist_rank(), len(dataset), bm._dist_size())
    for idx in tqdm(indices, disable=not bm._dist_is_main()):
        instance = dataset[idx]
        messages = []
        for user_content in instance["turns"]:
            messages.append({"role": "user", "content": user_content})
            input_text = bm._apply_chat_template(tokenizer, messages, args.enable_thinking)
            input_ids = tokenizer.encode(input_text, return_tensors="pt").to(target.device)

            response = {}
            response[1] = dflash_generate(
                draft_model,
                target=target,
                input_ids=input_ids,
                max_new_tokens=args.max_new_tokens,
                stop_token_ids=[tokenizer.eos_token_id],
                temperature=args.temperature,
                block_size=1,
                return_stats=True,
            )
            response[block_size] = dflash_generate_refine(
                draft_model,
                target=target,
                input_ids=input_ids,
                max_new_tokens=args.max_new_tokens,
                stop_token_ids=[tokenizer.eos_token_id],
                temperature=args.temperature,
                block_size=block_size,
                refine_passes=args.refine_passes,
                return_stats=True,
            )

            refine_response = response[block_size]
            generated_ids = refine_response.output_ids[0, refine_response.num_input_tokens:]
            output_text = tokenizer.decode(generated_ids, skip_special_tokens=True)
            messages.append({"role": "assistant", "content": output_text})
            responses.append(response)

    if bm._dist_size() > 1:
        responses = bm._dist_gather(torch_dist, responses, dst=0)
        if not bm._dist_is_main():
            return
        flattened = []
        for part in responses:
            flattened.extend(part)
        responses = flattened

    _print_refine_summary(responses, block_size, args.refine_passes)


def main() -> None:
    parser = argparse.ArgumentParser(description="DFlash refine benchmark (Transformers backend)")
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--draft-model", type=str, required=True)
    parser.add_argument("--dataset", type=str, default="gsm8k")
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--block-size", type=int, default=None)
    parser.add_argument("--max-samples", type=int, default=128)
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument("--refine-passes", type=int, default=2)

    args = parser.parse_args()

    assert not (args.enable_thinking and any(x in args.model.lower() for x in ["qwen3-4b", "qwen3-8b"])), (
        "DFlash draft models for Qwen3-4B and Qwen3-8B were not trained with thinking traces. "
        "Using --enable-thinking will lead to suboptimal performance."
    )

    _run_transformers_refine(args)


if __name__ == "__main__":
    main()
