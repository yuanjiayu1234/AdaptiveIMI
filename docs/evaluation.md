# Reproducing a paired evaluation

[Overview](../README.md) · [Installation](installation.md) · [Method contract](methods.md)

Use the benchmark CLI for a small paired check. Use the [checkpointed suite](../tools/eval_suite/README.md) for long runs and comparisons with trained partitions. Neither workflow supplies a model or evaluation corpus.

## Prepare local inputs

Run from the checkout root with `MODEL` set to an absolute local checkpoint directory. Obtain the original task files under their applicable terms. Keep evaluation prompts separate from partition training and selection.

| Dataset | Example input | Expected format |
|---|---|---|
| LongBench | `data/benchmarks/longbench/qasper.jsonl` | One original example per line with context, input and answers. Keep task metadata. |
| RULER | `data/benchmarks/ruler/llama3-n50/16384/fwe/validation.jsonl` | Prepared prompts with `input` and `outputs`. Preserve the task, generation recipe, tokenizer and length. |
| LongBench v2 | `data/benchmarks/longbenchv2/data.json` | Official JSON records with context, question, choices A–D and answer. |

See [adapter formats and scoring](../adaptive_imi/benchmarks/README.md). RULER inputs are already formatted. Avoid wrapping them in a second chat template. Record the actual token count under the evaluation tokenizer.

## Compare Full and AdaptiveIMI

The following Bash commands generate two configs for the same first ten Qasper examples. Use a fresh directory each time. This small check uses sequential partitions and does not reproduce trained weights or paper scores.

```bash
set -eu
: "${MODEL:?Set MODEL to a local checkpoint directory}"
export RUN="$PWD/artifacts/benchmarks/paired-001"
export TASK=qasper DATASET=longbench
export INPUT="$PWD/data/benchmarks/longbench/qasper.jsonl"
mkdir -p "$(dirname "$RUN")"
mkdir "$RUN"
git rev-parse HEAD > "$RUN/revision.txt"
python -m pip freeze > "$RUN/environment.txt"
sha256sum "$INPUT" > "$RUN/input.sha256"
python - <<'PY'
import json, os
from pathlib import Path
e = os.environ
root = Path(e["RUN"])
for name in ("full", "adaptive_imi"):
    inference = dict(backend=name, prefill_chunk_size=2048, truncation="error",
                     sampling=dict(temperature=0.0))
    if name == "adaptive_imi":
        inference["imi"] = dict(k_policy="adaptive", candidate_mode="all",
                                retrieval_budget=0.10, partition="sequential_rope_pairs")
    cfg = dict(dataset=dict(name=e["DATASET"], task=e["TASK"], path=e["INPUT"],
                            start=0, limit=10),
               model=dict(path=e["MODEL"], dtype="bf16", device="cuda:0",
                          local_files_only=True, chat_template="auto"),
               inference=inference, output=str(root/f"{name}.jsonl"), seed=42)
    (root/f"{name}.json").write_text(json.dumps(cfg, indent=2))
PY
for method in full adaptive_imi; do
  python -m adaptive_imi.benchmarks --config "$RUN/$method.json"
done
```

For RULER rerun the block with a new `RUN`, `DATASET=ruler`, `TASK=fwe` and the prepared RULER `INPUT` above. For a trained comparison change the sparse config to `partition="learned"` with an absolute `partition_path` and record the file hash. Keep all other settings identical. The CLI resolves relative dataset and output paths against the config directory.

## Verify the comparison

```bash
python - <<'PY'
import json, os
from pathlib import Path
root = Path(os.environ["RUN"])
def load(name):
    p = root/f"{name}.jsonl"
    rows = [json.loads(line) for line in p.read_text().splitlines()]
    print(name, len(rows), json.loads(Path(str(p)+".scores.json").read_text()))
    return rows
a, b = load("full"), load("adaptive_imi")
assert len(a) == len(b) == 10
assert [r["prompt_sha256"] for r in a] == [r["prompt_sha256"] for r in b]
assert not any(r["truncated"] for r in a+b)
PY
```

A successful run produces predictions, `.jsonl.config.json` and `.jsonl.scores.json`. Compare task aggregates on the 0–100 scale and inspect paired predictions. The CLI refuses to overwrite results. A partial JSONL without a summary is incomplete. Choose a new output path after a failure. If inputs exceed the model limit, choose an appropriate model or explicitly document a separate middle-truncation protocol.

Report sample IDs, model and tokenizer revisions, dataset hash, partition hash, commit, hardware, dtype, context lengths, chat template, stopping policy, batch size and seed. Separate tasks and lengths. For timing, warm up compilation and graph capture, synchronize GPU measurements and report first-token latency, index-ready time and steady-state time per generated token separately. The quality CLI alone does not establish a speedup.
