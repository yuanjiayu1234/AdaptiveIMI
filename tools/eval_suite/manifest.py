"""Build a frozen, model-specific LongBench + RULER evaluation manifest.

Records per-file SHA-256, per-sample prepared prompt token SHA-256, actual token
lengths under the target tokenizer, and truncation status. Never modifies source
datasets and never overwrites an existing manifest with different contents.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import statistics
import sys

from adaptive_imi.benchmarks import DatasetRegistry
from adaptive_imi.benchmarks.config import InferenceConfig, ModelSource
from adaptive_imi.benchmarks.runner import prepare_tokens
from tools.run_checkpoint import atomic_json, file_hash

LONGBENCH_EN_TASKS = (
    "narrativeqa",
    "qasper",
    "multifieldqa_en",
    "hotpotqa",
    "2wikimqa",
    "musique",
    "gov_report",
    "qmsum",
    "multi_news",
    "trec",
    "triviaqa",
    "samsum",
    "passage_count",
    "passage_retrieval_en",
    "lcc",
    "repobench-p",
)

RULER_TASKS = (
    "niah_single_1",
    "niah_single_2",
    "niah_single_3",
    "niah_multikey_1",
    "niah_multikey_2",
    "niah_multikey_3",
    "niah_multivalue",
    "niah_multiquery",
    "vt",
    "cwe",
    "fwe",
    "qa_1",
    "qa_2",
)

DEFAULT_RULER_LENGTHS = (8192, 16384, 32768, 65536, 98304)


def collect_sources(
    *,
    data_root: Path = Path("data"),
    include_longbench: bool = True,
    longbench_tasks: tuple[str, ...] = LONGBENCH_EN_TASKS,
    ruler_lengths: tuple[int, ...] = DEFAULT_RULER_LENGTHS,
    ruler_tasks: tuple[str, ...] = RULER_TASKS,
    ruler_subdir: str = "benchmarks/ruler/llama3-n50",
) -> list[dict]:
    """Return ordered dataset file descriptors to freeze into a manifest."""
    sources: list[dict] = []
    if include_longbench:
        for task in longbench_tasks:
            path = data_root / "benchmarks" / "longbench" / f"{task}.jsonl"
            if not path.is_file():
                raise FileNotFoundError(f"missing LongBench source file: {path}")
            sources.append(dict(dataset="longbench", task=task, nominal_length=0, path=path))
    for length in ruler_lengths:
        for task in ruler_tasks:
            path = data_root / ruler_subdir / str(length) / task / "validation.jsonl"
            if not path.is_file():
                raise FileNotFoundError(f"missing RULER source file: {path}")
            sources.append(dict(dataset="ruler", task=task, nominal_length=int(length), path=path))
    return sources


def build_manifest_units(
    sources: list[dict],
    *,
    tokenizer,
    model_path: str,
    model_limit: int,
    max_model_len: int = 131072,
    truncation: str = "error",
    enable_thinking: bool = False,
    progress_stream=None,
) -> tuple[list[dict], dict]:
    """Tokenize all source rows with the target tokenizer and return (units, summary)."""
    model_source = ModelSource(model_path, enable_thinking=enable_thinking)
    infer_cfg = InferenceConfig(max_model_len=max_model_len, truncation=truncation)
    units: list[dict] = []
    lengths_by_bucket: dict[str, list[int]] = defaultdict(list)
    truncated_by_bucket: dict[str, int] = defaultdict(int)

    total_sources = len(sources)
    for src_idx, src in enumerate(sources, 1):
        path = Path(src["path"])
        rel_file = path.as_posix()
        sha = file_hash(path)
        dataset = DatasetRegistry.create(src["dataset"], src["task"])
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        bucket = f"{src['dataset']}:{src['nominal_length']}"
        src_max = 0
        src_trunc = 0
        for row_idx, raw in enumerate(rows):
            sample = dataset.parse(raw, row_idx)
            ids, info = prepare_tokens(
                sample,
                tokenizer,
                model_source,
                infer_cfg,
                sample.max_tokens,
                model_limit,
            )
            prompt_sha = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
            actual_len = int(info["actual_prompt_tokens"])
            is_trunc = bool(info["truncated"])
            src_max = max(src_max, actual_len)
            if is_trunc:
                src_trunc += 1
            units.append(
                dict(
                    file=rel_file,
                    file_sha256=sha,
                    source_row=row_idx,
                    dataset=src["dataset"],
                    task=src["task"],
                    nominal_length=int(src["nominal_length"]),
                    max_tokens=int(sample.max_tokens),
                    prompt_sha256=prompt_sha,
                    actual_prompt_tokens=actual_len,
                    original_prompt_tokens=int(info["original_prompt_tokens"]),
                    truncated=is_trunc,
                    chat_template_applied=bool(info["chat_template_applied"]),
                )
            )
            lengths_by_bucket[bucket].append(actual_len)
            if is_trunc:
                truncated_by_bucket[bucket] += 1
        if progress_stream is not None:
            label = f"{src['dataset']}/{src['nominal_length']}/{src['task']}" if src["nominal_length"] else f"{src['dataset']}/{src['task']}"
            print(
                f"[{src_idx}/{total_sources}] {label}: {len(rows)} samples, max_tokens={src_max}, truncated={src_trunc}",
                file=progress_stream,
                flush=True,
            )

    bucket_summary = {}
    for bucket, vals in sorted(lengths_by_bucket.items()):
        bucket_summary[bucket] = dict(
            samples=len(vals),
            min_tokens=min(vals),
            median_tokens=int(statistics.median(vals)),
            max_tokens=max(vals),
            truncated=int(truncated_by_bucket[bucket]),
        )
    summary = dict(
        model=model_path,
        model_limit=int(model_limit),
        max_model_len=int(max_model_len),
        truncation=truncation,
        enable_thinking=bool(enable_thinking),
        total_samples=len(units),
        buckets=bucket_summary,
    )
    return units, summary


def write_frozen_manifest(output: Path, units: list[dict], summary: dict) -> Path:
    """Atomically write manifest.json and manifest.summary.json without silent overwrite."""
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        existing = json.loads(output.read_text(encoding="utf-8"))
        if existing != units:
            raise FileExistsError(f"existing manifest differs from newly built manifest: {output}")
    else:
        atomic_json(output, units)
    summary_path = output.with_suffix(".summary.json")
    atomic_json(summary_path, summary)
    return output


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--data-root", type=Path, default=Path("data"))
    p.add_argument("--qwen3-yarn", action="store_true")
    p.add_argument("--no-longbench", action="store_true")
    p.add_argument("--ruler-lengths", default="8192,16384,32768,65536,98304")
    p.add_argument("--max-model-len", type=int, default=131072)
    p.add_argument("--truncation", choices=["error", "middle"], default="error")
    a = p.parse_args()

    from transformers import AutoConfig, AutoTokenizer

    config = AutoConfig.from_pretrained(a.model, local_files_only=True)
    if a.qwen3_yarn:
        from adaptive_imi.models.rope import qwen3_yarn_config
        config = qwen3_yarn_config(config)
    tokenizer = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    lengths = tuple(int(x) for x in a.ruler_lengths.split(",") if x.strip())
    sources = collect_sources(
        data_root=a.data_root,
        include_longbench=not a.no_longbench,
        ruler_lengths=lengths,
    )
    units, summary = build_manifest_units(
        sources,
        tokenizer=tokenizer,
        model_path=a.model,
        model_limit=int(config.max_position_embeddings),
        max_model_len=a.max_model_len,
        truncation=a.truncation,
        progress_stream=sys.stderr,
    )
    summary["qwen3_yarn"] = bool(a.qwen3_yarn)
    write_frozen_manifest(a.output, units, summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
