# AdaptiveIMI Library

AdaptiveIMI is a CUDA inference library for long-context decoder-only models. It supports dense Llama, Qwen2 and Qwen3 architectures. Use the same generation API to compare Full Attention with sparse retrieval or to integrate your own attention backend.

| I want to… | Start here |
|---|---|
| Install from source and run a local model | [Installation and first generation](docs/installation.md) |
| Add a checkpoint architecture | [Model adapter guide](docs/adding_models.md) |
| Add an evaluation dataset | [Dataset adapter guide](docs/adding_datasets.md) |
| Load external adapters on all workers | [Plugin examples](examples/plugins/README.md) |
| Add an attention method without changing the engine | [Backend integration contract](docs/methods.md) |
| Score LongBench, LongBench v2 or RULER and measure throughput | [Evaluation and reproduction](docs/evaluation.md) |
| Run a resumable multi-method comparison | [Evaluation suite](tools/eval_suite/README.md) |
| Learn a model-specific partition | [Offline training and diagnostics](tools/research/README.md) |

## How inference works

Full Attention keeps the full KV history on the GPU. AdaptiveIMI builds a per-layer index during prefill, stores reordered prompt KV in pinned host memory and chooses GPU storage when preparing decode. During decode it retrieves clusters under a token budget. Long generations can also use chunked generated-KV maintenance.

The example below uses a local checkpoint and a text file you supply. See [installation](docs/installation.md) for dependencies and environment variables.

```python
import os
from pathlib import Path
import torch
from adaptive_imi import AdaptiveIMIConfig, LLM, SamplingParams

llm = LLM(
    model=os.environ["MODEL"], local_files_only=True,
    device="cuda:0", dtype=torch.bfloat16, prefill_chunk_size=2048,
    attention_backend="adaptive_imi",
    imi_config=AdaptiveIMIConfig(
        partition="sequential_rope_pairs", retrieval_budget=0.10,
        k_policy="adaptive", candidate_mode="all",
    ),
)
prompt = Path(os.environ["PROMPT"]).read_text(encoding="utf-8")
result = llm.generate([prompt], SamplingParams(max_tokens=32, temperature=0))[0]
print(len(result.prompt_token_ids), result.outputs[0].text)
```

- For the dense baseline use `attention_backend="full"` and omit `imi_config`.
- The example uses sequential RoPE pairs so it needs no learned artifact. For trained retrieval use `partition="learned"` and `partition_path` pointing to a matching JSON. Model weights, learned partitions and benchmark inputs are supplied separately.
- The 10% budget applies to the indexed middle of the prompt. The fixed prefix and suffix default to 4 and 64 tokens. Short prompts can use dense attention. The default sparse threshold is 2,048 tokens. The example explicitly overrides both legacy policy settings. See [configuration](adaptive_imi/config/adaptive_imi.py).

### GPU memory planning

Leave `cache_pages` and `cache_memory_bytes` unset for automatic placement.
Each native CUDA replica checks free memory after prefill. If its packed prompt
KV, decode workspaces and `cache_reserve_bytes` fit together, it copies the
indexed KV to the GPU once. Otherwise it keeps the prompt in pinned host memory
and uses a GPU page cache. Joint decode makes one decision for all sparse
length groups on that replica. Both paths use the same retrieval budget.

Allow pinned host memory for the prompt in either mode. The one-time upload
can increase the delay between the first and second tokens. To select paged
offload explicitly, set `cache_memory_bytes` to cap page storage or
`cache_pages` to request an exact capacity. Increase `cache_reserve_bytes`
to leave more space for temporary allocations. The
`adaptive_imi.cache.adaptive_imi` logger reports the chosen mode at INFO level.

## Batches and devices

`LLM.generate` accepts a list of prompts. Standard adapters group by token length and return results in input order. The optional `joint_decode=True` shares model projections across length groups with greedy sampling. Each group still has its own attention state. Reduce the local batch size if all groups' indexes and buffers cannot fit at once.

For single-host data parallelism use [DataParallelLLM](adaptive_imi/api/data_parallel.py) with `devices=[0, 1]` and a per-device `batch_size`. Each device needs space for a model replica. Use visible GPU indices and call `close()` when finished. This API targets offline batches. It does not implement continuous serving or tensor parallelism.

Keep model revision, tokenizer, input tokens, generation settings and batch shape fixed when comparing runs. Small numeric differences can change generated text. [Evaluation](docs/evaluation.md) describes how to check paired inputs and scores.

From the repository root, generate from one or more UTF-8 files with the
[batch example](examples/basic_generate.py). Each file is a complete raw prompt.
Set `MODEL` and `PROMPT` as in the installation guide.

```bash
python -m examples.basic_generate --model "$MODEL" --devices 0 --batch-size 2 "$PROMPT" /path/to/second-prompt.txt
```

Pass different files for independent requests. To use two GPUs, expose both with
`CUDA_VISIBLE_DEVICES=0,1` and pass `--devices 0,1`. In Python scripts, create the
worker pool inside an `if __name__ == "__main__":` guard.

## Evaluate a checkpoint

Use the [same command](docs/evaluation.md) across supported architectures and
datasets. Set `DATA` to your prepared benchmark directory. The following command
uses sequential RoPE pairs and a 10% middle-token retrieval budget.

```bash
python -m adaptive_imi.benchmarks --model "$MODEL" --method adaptive_imi \
  --dataset longbench --task qasper --input "$DATA/longbench/qasper.jsonl" \
  --devices 0 --batch-size 2 --limit 2 --output "$(mktemp -d)/predictions.jsonl"
```

Switch to `--method full` for dense attention. Use `--mode performance` with
`--output-length` for fixed-length generation. Keep quality runs separate.

## Project resources

[Benchmark adapters](adaptive_imi/benchmarks/README.md) · [CUDA sources](adaptive_imi/kernels/csrc/) · [Tests](tests/)

This repository is under preparation for release. Check the repository and third-party license terms before redistribution.


## Legacy versions

The three historical branches under `legacy/` are deprecated. Use `main` for the current API and installation instructions.
