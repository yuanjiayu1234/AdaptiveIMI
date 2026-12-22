# Resumable multi-method evaluation

[Installation](../../docs/installation.md) · [Small paired run](../../docs/evaluation.md)

Run these Bash commands from the repository root. Use a local model **directory**, a matching tokenizer, the original data files and sufficient GPU and host memory. An empty cache is supported. No precomputed baseline is required.

| Method | Retrieval |
|---|---|
| `full` | Dense Full Attention |
| `sequential` | AdaptiveIMI with sequential RoPE pairs |
| `kmeans` | Full-dimensional Lloyd clustering reference with `ceil(middle_tokens / 16)` clusters |
| `trained` | AdaptiveIMI with a model-specific learned partition |

The [run protocol](store.py) uses BF16, greedy decoding and 2,048-token prefill chunks. Sparse methods use a 10% middle-token budget, 4 prefix tokens and 64 suffix tokens. KMeans is a quality reference. Its construction cost and cluster count can differ from the product index.

## Freeze one input set

The following example selects the 8K RULER tasks. Provide all required `data/benchmarks/ruler/llama3-n50/8192/<task>/validation.jsonl` files. See [manifest.py](manifest.py) for task lists and prompt preparation. The nominal length identifies the source set. Actual lengths depend on tokenization.

```bash
set -eu
export MODEL=/absolute/path/to/local/model
export OUT="$PWD/artifacts/evaluations/suite-001"
mkdir -p "$OUT"
COMMON=(--model "$MODEL" --max-model-len 131072 --truncation error)
python -m tools.eval_suite.manifest "${COMMON[@]}" --no-longbench --ruler-lengths 8192 --output "$OUT/manifest.json"
```

Set the maximum length to match the model. For explicit Qwen3 YaRN scaling add `--qwen3-yarn` to `COMMON` before creating the manifest and use the same options for every run. This selects the library's factor-4, original-32768 configuration. Omit both dataset-selection flags for the default English LongBench tasks and RULER lengths 8192, 16384, 32768, 65536 and 98304. Supply the LongBench files at `data/benchmarks/longbench/<task>.jsonl`. Use a fresh directory when changing the protocol.

## Run methods independently

```bash
for method in full sequential kmeans; do
  python -m tools.eval_suite.run "${COMMON[@]}" --manifest "$OUT/manifest.json" --root "$OUT/cache" --method "$method" --receipt "$OUT/$method.json"
done
```

For the learned method supply a [trained partition](../../examples/partition_tools/README.md) with a matching `model_config_sha256`. A partition trained with different RoPE settings may fail this check.

```bash
export PARTITION=/absolute/path/to/partition.json
python -m tools.eval_suite.run "${COMMON[@]}" --manifest "$OUT/manifest.json" --root "$OUT/cache" --method trained --partition "$PARTITION" --receipt "$OUT/trained.json"
```

After interruption restore the same environment variables and `COMMON` array, then rerun the interrupted method with the same manifest, cache and receipt. Completed sample units are verified and skipped. Do not run two writers for the same identity. A receipt points to a run directory and does not certify completion. Preserve the cache, receipts, manifest and input files together.

## Report matched samples

```bash
python - <<'PY'
import json, os
from pathlib import Path
out = Path(os.environ["OUT"])
paths = {m: str(out/f"{m}.json") for m in ("full","sequential","kmeans","trained")}
(out/"receipts.json").write_text(json.dumps(paths, indent=2))
PY
python -m tools.eval_suite.report --manifest "$OUT/manifest.json" --receipts "$OUT/receipts.json" --output "$OUT/report"
```

Inspect `REPORT.md`, `results.csv` and `summary.json`. Verify method coverage and prompt hashes before interpreting paired differences. Missing methods or incomplete groups do not count as zero. If you only have the baseline methods, leave the trained receipt absent. Use a separate receipt and report directory for each additional trained partition.
