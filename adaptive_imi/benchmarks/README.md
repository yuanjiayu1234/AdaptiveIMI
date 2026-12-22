# Independent benchmark integration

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

The runner processes requests sequentially, preserving per-sample limits and
stopping. This is benchmark integration, not a serving scheduler. Dataset defaults
control whether chat templating is appropriate, while `model.chat_template` can
explicitly override that policy. Tokenization happens exactly once; middle
truncation must be explicitly enabled and reserves space for generated tokens.
RULER defaults to no additional chat wrapper to preserve its prepared prompt.

`output` creates three files: predictions JSONL, `.config.json`, and `.scores.json`.
Existing files cause an error. A failure retains partial predictions and propagates;
no successful summary is written for an incomplete run. Scores are 0–100 aggregates,
per-sample scores 0–1. Wall time is diagnostic and includes scoring, not baseline TPOT.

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
