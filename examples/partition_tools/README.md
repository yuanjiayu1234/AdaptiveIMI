# Offline partition learning

The tools use production native eight-way clustering, GQA centroid scoring and
hard token-budget selection. Model Q/K is collected after Q/K normalization and
RoPE via the registered model adapter. Dense causal prefill is chunked and only
one layer's K/V remains resident. No raw K/V corpus is written to disk.

New code locations:

- `adaptive_imi/models/rope.py`: explicit Qwen3 YaRN config helper, shared by ordinary inference and calibration.
- `examples/partition_data.py`: local source preparation.
- `examples/partition_eval.py`: sequential/random/learned partition comparison.
- `examples/partition_train.py`: experimental local search, validation fallback and independent test.
- `examples/partition_tools/`: shared data, metrics, runtime and CLI implementation.
- `tests/test_partition_training*.py`: CPU contracts and CUDA/decode parity.

No existing inference kernels or performance switches are changed. Run commands
from the repository root using an environment with the project's CUDA dependencies.

## Data

```bash
python -m examples.partition_data \
  --source-root /path/to/source-data \
  --output-dir /tmp/partition-data
```

Source provenance is explicit. BookSum uses `train.csv` chapter text, grouped by
book ID before concatenation. NoLiMa uses the five local haystack files: these are
NOT asserted to be an official train split. The local BABILong archive contains
bAbI training stories, not generated noisy long-context evaluation tasks. Answers
and support IDs after tabs are removed. Tasks are assigned to splits before
chunking. Train/validation/test documents are disjoint, including all chunks.
No LongBench or RULER sample enters this preparation path. Output directories must
be new; input hashes and source records are retained.

Each length uses the exact first N tokenizer IDs, including the tokenizer's
special tokens; there is no chat template, repeat-padding or decode/re-encode.
Short documents fail explicitly. Select sufficiently long records for a campaign;
record their IDs, hashes and selection rule. Use the same records and exact IDs
for every partition. Calibration here measures plain-text continuation and does
not replace instruction-task evaluation.

## Explicit Qwen3 YaRN

Qwen's recommended extension uses factor 4, original length 32768, max length
131072: https://huggingface.co/Qwen/Qwen3-8B . The helper supports both installed
Transformers `rope_parameters` and older `rope_scaling` configurations. It changes
a copy of the config, never the checkpoint on disk. Static YaRN also applies at
8K/32K; compare partitions under the same config rather than switching by length.

```python
from transformers import AutoConfig
from adaptive_imi import LLM, AdaptiveIMIConfig
from adaptive_imi.models.rope import qwen3_yarn_config

path = '/path/to/models/Qwen3-8B'
config = qwen3_yarn_config(AutoConfig.from_pretrained(path, local_files_only=True))
llm = LLM(model=path, config=config, local_files_only=True,
          prefill_chunk_size=2048,
          imi_config=AdaptiveIMIConfig(partition='learned', partition_path='partition.json',
                                      k_policy='adaptive', candidate_mode='all'))
```

`max_model_len` alone does not enable YaRN. Both logits and all calibration Q/K
must use the extended config. Do not transfer a Llama partition to Qwen or a
non-YaRN Qwen partition to YaRN. The offline loader checks the serialized model
config fingerprint for newly trained artifacts. The existing inference loader
only reads groups: the caller must use the recorded model and RoPE configuration.

## Evaluate

```bash
python -m examples.partition_eval --model /path/to/llama \
  --prompts /tmp/partition-data/test.jsonl --output-dir /tmp/partition-eval \
  --lengths 8192 --queries 64 --random-partitions 3

python -m examples.partition_eval --model /path/to/models/Qwen3-8B \
  --qwen3-yarn --prompts /path/to/long-test.jsonl \
  --output-dir /tmp/qwen-partition-eval --lengths 8192,32768,131072
```

Use `--partition name=/path/to/partition.json` repeatedly to compare learned
files. Old `layer_groups` are expanded, checked for missing/overlapping layers,
and `k_values`/`K` removed. This deliberately compares partitions under the same
length-dependent K policy, not old training conditions. Layer/head geometry must
match the selected model. `--layers 0,16,31 --queries 4` is a fast diagnostic,
not a complete evaluation. Full default is all layers, last 64 prompt queries.

Metrics:

- `coverage`: per-query-head attention mass conditional on positions before the last 64 tokens, including the static prefix. This is the search objective.
- `full_coverage`: complete causal attention mass; available suffix and prefix are always retained. Future keys are masked before normalization.
- `candidate_recall`: Recall@100 averaged across individual query heads.
- `grouped_query_recall`: Recall@100 for the sum of GQA query heads, matching the old evaluator's query definition (but not its budget overshoot).
- `oracle_at_selected_count`: unconstrained top-token conditional mass at the actual selected token count, not a KMeans upper-bound claim.
- `selected_tokens`, cluster count, maximum cluster size, K values and pair variance: diagnostics for budget use and initialization.

`run.json` records model config, RoPE, code hashes, versions and fixed native
seed salts. `inputs.json`, streaming `metrics.jsonl` and `summary.json` retain
provenance and results. Failure preserves partial metrics. A completed summary
is only written after all records finish. No benchmark task score is inferred.

## Train

```bash
python -m examples.partition_train --model /path/to/llama \
  --train /path/to/train.jsonl --validation /path/to/validation.jsonl \
  --test /path/to/test.jsonl --output-dir /tmp/partition-training \
  --lengths 8192,32768 --iterations 4 --candidates 4 --minimum-gain 0.001
```

For Qwen add `--qwen3-yarn`. Native init seeds are fixed, not user-tunable; the CLI
seed controls search proposals. Search starts at sequential pairs. Pair variance
balances candidate proposal probabilities; it is only a heuristic, never the
acceptance objective. Every candidate is evaluated on all training prompts and
configured lengths with native retrieval. Heads independently choose the best
candidate whose paired gain exceeds `minimum_gain + 1.96 * standard_error`.
Statistics aggregate chunks and lengths by original document, not query/head
pseudo-replicates. This heuristic is not a multiple-comparison-corrected proof.
Search stops if no head changes or iteration budget is exhausted.

Validation compares the frozen trained partition to sequential and independently
falls back each head. Test is evaluated once after fallback and never chooses a
candidate. `partition.json` loads with the existing `partition='learned'` API;
checkpoints and decision logs remain inspectable. Unevaluated layers stay
sequential. Data-size guards require 50 train / 20 validation / 20 test records
and all three sources; `--smoke` explicitly relaxes those guards and labels the
artifact `smoke_only`. Validate learned partitions on held-out downstream tasks before deployment.
