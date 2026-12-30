"""Generate from UTF-8 prompt files with one replica per visible GPU."""
import argparse
from pathlib import Path

import torch

from adaptive_imi import AdaptiveIMIConfig, DataParallelLLM, SamplingParams, load_plugins


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plugin", action="append", default=[], help="Trusted registration module")
    parser.add_argument("--model", required=True)
    parser.add_argument("--devices", default="0", help="Visible GPU indices, for example 0,1")
    parser.add_argument("--batch-size", type=int, default=1, help="Requests per device")
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--joint-decode", action="store_true")
    parser.add_argument("--method", choices=["adaptive_imi", "full"], default="adaptive_imi")
    parser.add_argument("files", type=Path, nargs="+")
    args = parser.parse_args()
    load_plugins(*args.plugin)
    prompts = [p.read_text(encoding="utf-8") for p in args.files]
    devices = [int(d) for d in args.devices.split(",")]
    config = None
    if args.method == "adaptive_imi":
        config = AdaptiveIMIConfig(partition="sequential_rope_pairs", retrieval_budget=0.10,
                                   k_policy="adaptive", candidate_mode="all")
    with DataParallelLLM(model=args.model, local_files_only=True, dtype=torch.bfloat16,
                         devices=devices, batch_size=args.batch_size,
                         joint_decode=args.joint_decode, prefill_chunk_size=2048,
                         attention_backend=args.method, imi_config=config) as llm:
        outputs = llm.generate(prompts, SamplingParams(max_tokens=args.max_tokens))
    for path, result in zip(args.files, outputs, strict=True):
        print(f"--- {path} ({len(result.prompt_token_ids)} input tokens) ---")
        print(result.outputs[0].text)


if __name__ == "__main__":
    main()
