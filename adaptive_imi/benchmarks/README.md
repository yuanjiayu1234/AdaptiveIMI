# Benchmark configuration and adapters

[Command-line walkthrough](../../docs/evaluation.md) · [Example configurations](../../configs/benchmarks/)

Datasets, model architectures and inference options have independent interfaces.
The runtime does not import the original research repository. Model weights and
benchmark data are supplied separately and are not included in the package.

```mermaid
flowchart LR
  D[DatasetConfig] --> R[DatasetRegistry]
  R --> S[BenchmarkSample]
  S --> B[Benchmark runner]
  M[ModelSource] --> A[ModelRegistry]
  A --> L[LLM]
  I[InferenceConfig] --> L
  B --> L
  L --> P[Predictions]
  P --> E[Dataset scorer]
```

Install model and benchmark dependencies with `pip install '.[models,benchmarks]'`.
CUDA attention dependencies/toolkit still follow the main README.

```
python -m adaptive_imi.benchmarks --list-datasets --list-models
python -m adaptive_imi.benchmarks --config configs/benchmarks/longbench-llama.json
```

Edit dataset and model paths in the example configuration. Relative dataset paths
and paths beginning `./` or `../` resolve relative to the configuration file.
Model identifiers can also refer to the local model hub cache. Set
`local_files_only=false` explicitly to allow downloading model files. For a dataset
hub source use `hf://owner/dataset`; this explicit source may download data.

Supported datasets:

- LongBench: all 21 packaged task templates, task-specific generation lengths and
  metrics; `_e` task suffix reuses the base template and reports length buckets.
- LongBench v2: local JSON array/ID mapping or JSONL, `context`, `question`,
  `choice_A` through `choice_D`, and `answer`. Reports overall MCQ accuracy and
  difficulty/length/domain subgroup scores. Completed thinking blocks are removed
  before extracting the final answer; unfinished thinking is not an answer.
- RULER: standard prepared JSONL with `input`, `outputs`, and optional `index`.
  Supports the 13 standard named tasks. Input generation remains a separate data
  preparation step; this module does not silently generate substitute samples.

## Reproduce a run from JSON

Use `--config` on its own. For an existing run, copy its `.config.json` sidecar
and change `output` to an unused path. For example, save this file next to
the `model` and `data` directories and run with `--config /path/to/run.json`.

```json
{
  "dataset": {"name": "longbench", "task": "qasper", "path": "./data/qasper.jsonl", "limit": 2},
  "model": {"path": "./model", "devices": [0], "dtype": "bf16"},
  "inference": {
    "backend": "adaptive_imi", "batch_size": 2, "joint_decode": false,
    "prefill_chunk_size": 2048, "mode": "quality",
    "imi": {"partition": "sequential_rope_pairs", "retrieval_budget": 0.1,
            "k_policy": "adaptive", "candidate_mode": "all"}
  },
  "output": "./results/run.jsonl"
}
```

- Set `model.devices` to visible GPU indices such as `[0, 1]`. Each device holds one
  replica. Legacy `model.device` remains available for single-device configs.
- `inference.batch_size` limits requests per GPU. Multi-device runs and
  `inference.joint_decode` require greedy sampling. Input order is preserved.
- Set `inference.backend` to `full` and remove `imi` for dense attention.
  A learned partition uses `partition: "learned"` with `partition_path` relative
  to the config file. For static Qwen3 YaRN set `model.qwen3_yarn` to true.
- Dataset defaults select chat formatting. Override with `model.chat_template`
  set to `always` or `never`. RULER inputs are already formatted. Set
  `inference.truncation` to `middle` only if the protocol permits shortening.
- For throughput use `inference.mode` set to `performance` and set
  `inference.sampling.max_tokens` to a positive integer. Optionally specify
  `inference.input_length` for fixed real prefixes. Do not combine that field
  with middle truncation or `max_input_tokens`.

Predictions and resolved settings are saved separately. Existing files cause an
error. Failed runs can retain partial predictions without a completion summary.
Quality writes `.scores.json` and performance writes `.performance.json`.
See [timing and scoring](../../docs/evaluation.md) for units and interpretation.

## Extend the registries

Add a dataset by implementing `parse`, `score`, and `aggregate` from `base.py`, then
register its factory with `DatasetRegistry.register('my_dataset')`. The factory
receives the task name. No model changes are required. Add a model through the
existing `ModelRegistry.register('model_type')` adapter protocol; datasets need no
changes.

LongBench templates follow the reference benchmark distributed under the MIT
license retained in `resources/LICENSE-LongBench.txt`. Local metrics implement its
published task scoring rules. Optional ROUGE/tokenization/code-similarity packages
are loaded only when their metric is needed. RULER scoring follows its prepared
benchmark's all/any substring rules; no original runtime or generator is imported.
