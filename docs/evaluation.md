# Evaluate a model on a dataset

[Install](installation.md) · [Generate text](../README.md) · [Add a dataset](adding_datasets.md) · [Add a model](adding_models.md) · [Resumable comparisons](../tools/eval_suite/README.md)

Use `python -m adaptive_imi.benchmarks` for both scoring and throughput measurement.
Choose a local checkpoint, a dataset adapter and a file. The adapter handles prompt
formatting and scoring. The checkpoint determines the model architecture.

Use [trusted plugin modules](../examples/plugins/README.md) with repeated
`--plugin package.module` flags or set `ADAPTIVE_IMI_PLUGINS`. The same
selection applies to every replica. Keep the module names with your run config.

## Run a paired comparison

Run from the repository root after installing the model and benchmark extras.
Use Bash and point these variables at your own checkpoint and prepared data.

```bash
python -m adaptive_imi.benchmarks --list-models --list-datasets
export MODEL=/absolute/path/to/checkpoint
export DATA=/absolute/path/to/benchmarks
export RUN="$(mktemp -d)"
echo "$RUN"

common=(--model "$MODEL" --dataset longbench --task qasper
        --input "$DATA/longbench/qasper.jsonl" --limit 2
        --devices 0 --batch-size 2)
for method in full adaptive_imi; do
  python -m adaptive_imi.benchmarks "${common[@]}" \
    --method "$method" --output "$RUN/$method.jsonl"
done
```

The example scores two rows as an installation check. Omit `--limit` for the whole file.
Use `--start` to select a zero-based starting row. Each run requires a fresh output path.

| File | Contents |
|---|---|
| `NAME.jsonl` | One prediction in input order per row, with token IDs, prompt hash, task metadata and score from 0 to 1 |
| `NAME.jsonl.config.json` | Resolved run settings |
| `NAME.jsonl.scores.json` | Quality summary on a 0–100 scale, written only after completion |

Check that the methods saw the same inputs before comparing scores.

```bash
python - <<'PY'
import json, os
from pathlib import Path
root = Path(os.environ["RUN"])
def read(name):
    path = root / (name + ".jsonl")
    print(name, json.loads(Path(str(path) + ".scores.json").read_text()))
    return [json.loads(line) for line in path.read_text().splitlines()]
a, b = read("full"), read("adaptive_imi")
def keys(rows):
    return [(r["id"], r["prompt_sha256"]) for r in rows]
assert a and keys(a) == keys(b)
assert not any(r["truncated"] for r in a + b)
PY
```

## Change the model or dataset

Use the same command for dense Llama, Qwen2 and Qwen3 checkpoints. Change
`--model` and use inputs prepared for that tokenizer. For a Qwen3 checkpoint
requiring static 4× YaRN, pass `--qwen3-yarn` to both methods. This affects short
inputs too. Increasing a length cap alone does not extend RoPE.

| Adapter | CLI selection | Required fields |
|---|---|---|
| LongBench / LongBench-E | `--dataset longbench --task qasper` | Original task JSONL with context, input and answers. Keep task metadata. Use the corresponding task name including any `_e` suffix. |
| LongBench v2 | `--dataset longbenchv2` | JSON array, ID mapping or JSONL containing context, question, choice_A through choice_D and answer |
| RULER | `--dataset ruler --task fwe` | Prepared validation JSONL with input, outputs and optional answer_prefix and index |

Prepare RULER with the target tokenizer and model template. Its input is already
formatted. Do not apply a second chat template. Keep the generator revision, task,
seed, requested length and tokenizer revision with the data. For example, using
the variables above and an existing RULER file:

```bash
python -m adaptive_imi.benchmarks --model "$MODEL" \
  --dataset ruler --task fwe --input "$DATA/ruler/fwe/validation.jsonl" \
  --method adaptive_imi --budget 0.10 --devices 0 --batch-size 2 \
  --joint-decode --limit 2 --output "$RUN/fwe.jsonl"
```

## Choose devices and batch size

- `--devices 0` uses one GPU. `--devices 0,1,2,3` uses four replicas on one host.
  Indices refer to the visible devices after `CUDA_VISIBLE_DEVICES`. Each GPU must fit
  a full copy of the model. Do not start one CLI process per GPU.
- `--batch-size 2` allows up to two requests per GPU. Four GPUs can accept up to
  eight requests per wave. A smaller final wave is valid. Token lengths and
  generation limits can reduce effective parallelism.
- By default the engine batches equal lengths and processes different lengths in
  groups without padding. `--joint-decode` combines model projections across
  different lengths with separate attention state. It can increase memory use.
  Multi-GPU evaluation and joint decode use greedy sampling.
- Reduce batch size first if memory runs out. Host RAM is also needed for pinned
  KV storage on every replica. Data parallelism increases aggregate capacity
  across requests. A single request stays on one device.

## Measure throughput separately

Use the same input file and settings for each method. Choose a prefix that fits
every selected row and leaves space for the output within the model context.

```bash
for method in full adaptive_imi; do
  python -m adaptive_imi.benchmarks --model "$MODEL" \
    --dataset ruler --task fwe --input "$DATA/ruler/fwe/validation.jsonl" \
    --devices 0 --batch-size 2 --limit 2 --method "$method" \
    --mode performance --input-length 4096 --output-length 32 \
    --output "$RUN/speed-$method.jsonl"
done
```

Performance mode takes the first N prepared tokens when `--input-length` is set.
Short rows fail instead of being padded or repeated. Omit the flag to keep the
original lengths. Generation ignores EOS and returns the requested number of
tokens. A prefix can omit the question, so this mode produces no quality score.

`NAME.jsonl.performance.json` reports generated tokens divided by total measured
generation time across all devices. It includes prefill, index construction,
decode setup, generation, output handling and worker communication. It excludes
input preparation, scoring, file writes and a warm-up of up to eight generated
tokens for each new input shape. This measures end-to-end throughput. For
steady-state decode speed, measure the replay interval separately.
Each row records its wave number, size and elapsed seconds. Count each wave once.

## Defaults and reproducibility

Inline commands use BF16, greedy generation, a prefill chunk of 2,048 tokens and
the task generation limit unless overridden with `--max-tokens`. AdaptiveIMI uses
sequential RoPE pairs, adaptive K, all candidate clusters and a 10% retrieval
budget over the middle region. The default static regions contain 4 prefix and
64 suffix tokens. Inputs below 2,048 tokens use dense attention. A learned
partition is optional. Pass `--partition /path/to/partition.json` only with
its matching model and RoPE configuration. Omit sparse options for `--method full`.

For explicit truncation, alternative tokenizers or other sampling settings, use
`--config path/to/run.json` instead of inline arguments. The generated config
sidecar is a starting point. Change its output path before reuse. Legacy JSON
defaults remain unchanged. See the [configuration reference](../adaptive_imi/benchmarks/README.md).
For interrupted runs, use the [checkpointed evaluation suite](../tools/eval_suite/README.md).

Record the Git revision, package versions, GPU type, model and tokenizer revisions,
file hashes, sampling settings and batch layout. Compare scores by task and length.
Check for truncation and dense fallback. A small example verifies the pipeline
but does not establish accuracy across a benchmark.
