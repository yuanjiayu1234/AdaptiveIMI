# Add a dataset

[Plugin loading](../examples/plugins/README.md) · [Model adapters](adding_models.md) · [Evaluation](evaluation.md)

Use the existing adapter when only the file or split changes. To introduce new
prompt formatting or scoring, implement the
[dataset protocol](../adaptive_imi/benchmarks/base.py). The model and attention
backend do not need to know the dataset name.

## Run the minimal example

The [exact-match adapter](../examples/plugins/exact_match.py) accepts one raw
prompt per JSONL line. Each row needs a nonempty `prompt` string and a nonempty
`answers` array of accepted strings. `id` is optional and must be unique when
converted to a string. Set `MODEL` and `INPUT` to your local paths.

```bash
RUN=$(mktemp -d)
python -m adaptive_imi.benchmarks --plugin examples.plugins.exact_match \
  --model "$MODEL" --dataset exact_match --input "$INPUT" \
  --method full --devices 0 --batch-size 2 --limit 3 --output "$RUN/full.jsonl"
```

The example strips surrounding whitespace, compares case exactly and accepts
any one listed answer. It uses raw text and a 32-token generation cap. Use a
task's official scorer when its rules differ. Keep each comparison on the same
input IDs and data split.

## Implement your adapter

| Interface | Responsibility |
|---|---|
| `__init__(task=None)` | Accept the optional task selected by `--task` and reject unsupported tasks. |
| `parse(row, index)` | Return a `BenchmarkSample` with stable string ID, prompt, tuple of answers and positive generation limit. Keep metadata JSON-serializable. |
| `score(prediction, sample)` | Return a numeric score from 0 to 1 for a single generated answer. |
| `aggregate(scores, samples)` | Return a dictionary. Inherit `BaseDataset` for an arithmetic mean scaled to 0–100 and a sample count. |
| `register()` | Call `DatasetRegistry.register("my_dataset")(MyDataset)` at module level inside this hook. |

Set `use_chat_template=False` for preformatted prompts. Keep any answer prefix
separate to avoid adding it twice. The runner tokenizes, batches, restores input
order and scores predictions in the parent. Different generation limits can
split a batch. Performance mode bypasses scoring.

Test malformed records, duplicate IDs, multiple accepted answers, empty selections
and partial batches. Check that using `--start` preserves stable identities.
For multiple GPUs, change `--devices` and leave the adapter unchanged. Verify
that the paired `id` and `prompt_sha256` sequences match the single-device run.
Keep plugin versions and loading flags alongside the resolved JSON settings.
