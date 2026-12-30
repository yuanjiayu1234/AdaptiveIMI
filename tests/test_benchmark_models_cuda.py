"""Local checkpoint integration. Random weights exercise interfaces only."""
import json

import pytest
import torch

from adaptive_imi.benchmarks.__main__ import parse_args
from adaptive_imi.benchmarks.runner import run


def build_fixture(root, arch):
    transformers = pytest.importorskip("transformers")
    from tokenizers import Tokenizer, models, pre_tokenizers
    path = root / "model"
    tokenizer = Tokenizer(models.WordLevel({"[UNK]": 0, "A": 1, "x": 2}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    transformers.PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="[UNK]").save_pretrained(path)
    cfg = transformers.AutoConfig.for_model(
        arch, vocab_size=32, hidden_size=256, intermediate_size=512, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=1, head_dim=128, max_position_embeddings=4096,
        sliding_window=None, use_sliding_window=False, bos_token_id=1, eos_token_id=3)
    transformers.AutoModelForCausalLM.from_config(cfg).save_pretrained(path)
    rows = [dict(_id=str(i), context="x " * n, question="x", choice_A="A",
                 choice_B="B", choice_C="C", choice_D="D", answer="A")
            for i, n in enumerate([2100, 2150, 2100, 2200, 2300])]
    source = root / "items.json"
    source.write_text(json.dumps(rows))
    return ["--model", str(path), "--dataset", "longbenchv2", "--input", str(source),
            "--batch-size", "2", "--max-tokens", "4", "--joint-decode"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("arch", ["llama", "qwen2", "qwen3"])
def test_local_checkpoints(tmp_path, arch):
    args = build_fixture(tmp_path, arch)
    if arch == "qwen3":
        args.append("--qwen3-yarn")
    hashes = []
    for method in ("full", "adaptive_imi"):
        out = tmp_path / (method + ".jsonl")
        summary = run(parse_args(args + ["--method", method, "--output", str(out)]))
        assert summary["samples"] == 5
        rows = list(map(json.loads, out.read_text().splitlines()))
        assert [r["id"] for r in rows] == list("01234")
        assert all(r["actual_prompt_tokens"] >= 2048 for r in rows)
        hashes.append([r["prompt_sha256"] for r in rows])
    assert hashes[0] == hashes[1]


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="two visible GPUs required")
def test_real_data_parallel(tmp_path):
    args = build_fixture(tmp_path, "llama")
    out = tmp_path / "dp.jsonl"
    summary = run(parse_args(args + ["--devices", "0,1", "--output", str(out)]))
    assert summary["samples"] == 5
    rows = list(map(json.loads, out.read_text().splitlines()))
    assert [r["id"] for r in rows] == list("01234")
    assert [r["wave_size"] for r in rows] == [4, 4, 4, 4, 1]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_worker_uses_prepared_tokens_on_cuda(tmp_path):
    from adaptive_imi import DataParallelLLM, SamplingParams

    build_fixture(tmp_path, "llama")
    # The text would tokenize differently. A worker must consume the supplied IDs.
    prompts = ["x", "A", "x A"]
    rows = [[1, 2, 1], [2, 2], [1, 1]]
    with DataParallelLLM(model=str(tmp_path / "model"), devices=[0], batch_size=2,
                         attention_backend="full", local_files_only=True,
                         dtype=torch.bfloat16) as pool:
        results = pool.generate_rows(prompts, rows, SamplingParams(max_tokens=2))
    assert [r.prompt for r in results] == prompts
    assert [r.prompt_token_ids for r in results] == rows
