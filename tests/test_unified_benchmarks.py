"""Contract tests use short fixtures and do not measure model quality."""
import json
from pathlib import Path

import pytest

from adaptive_imi import LLM
from adaptive_imi.benchmarks.__main__ import parse_args
from adaptive_imi.benchmarks.config import RunConfig
from adaptive_imi.benchmarks.runner import run
from tests.fakes import FakeAttentionBackend, FakeModelAdapter


class Tokenizer:
    def encode(self, text, add_special_tokens=True):
        return list(range(1, len(text) + 1))


def engine():
    adapter = FakeModelAdapter()
    adapter.tokenizer = Tokenizer()
    adapter.decode = lambda ids: ["A"] * ids.shape[0]
    return LLM(model_adapter=adapter, backend=FakeAttentionBackend(), device="cpu")


def config(tmp_path, **inference):
    data = tmp_path / "source.jsonl"
    with data.open("w") as f:
        for i, text in enumerate(["abcd", "efgh", "ijklmnop", "qrstuv", "wxyz"]):
            print(json.dumps(dict(input=text, index=i, outputs=["A"])), file=f)
    return RunConfig.from_dict(dict(
        dataset=dict(path=str(data), name="ruler", task="qa_1"),
        model=dict(path="unused", device="cpu"), output=str(tmp_path / "out.jsonl"),
        inference=dict(backend="full", sampling={"max_tokens": 2}, **inference)))


def test_wave_order_and_incomplete_batch(tmp_path):
    c = config(tmp_path, batch_size=2)
    llm = engine()
    assert run(c, llm)["overall"] == 100
    rows = [json.loads(s) for s in (tmp_path / "out.jsonl").read_text().splitlines()]
    assert [r["wave_size"] for r in rows] == [2, 2, 2, 2, 1]
    assert [r["id"] for r in rows] == list("01234")
    assert [r["actual_prompt_tokens"] for r in rows] == [4, 4, 8, 6, 4]
    assert ("create_session", 2) in llm.engine.attention_backend.events
    assert "wall_seconds" not in rows[0]


def test_performance_never_reports_quality(tmp_path):
    c = config(tmp_path, batch_size=3, mode="performance", input_length=4)
    result = run(c, engine())
    assert result["generated_tokens"] == 10 and result["output_tokens_per_second"] > 0
    assert (tmp_path / "out.jsonl.performance.json").is_file()
    assert not (tmp_path / "out.jsonl.scores.json").exists()
    rows = [json.loads(s) for s in (tmp_path / "out.jsonl").read_text().splitlines()]
    assert len(rows) == 5 and all(r["actual_prompt_tokens"] == 4 and "score" not in r for r in rows)
    assert result["seconds"] == pytest.approx(sum({r["wave"]: r["wave_seconds"] for r in rows}.values()))


def test_no_padding_or_short_input_substitution(tmp_path):
    with pytest.raises(ValueError, match="real input"):
        run(config(tmp_path, mode="performance", input_length=5), engine())
    assert not (tmp_path / "out.jsonl.performance.json").exists()


BASE = "--model weights --input task.jsonl --dataset ruler --task fwe --output out.jsonl".split()


@pytest.mark.parametrize("extra", ["--devices 1,1", "--devices -1", "--batch-size 0",
                                   "--method full --budget 0.1", "--input-length 10",
                                   "--mode performance", "--config other.json"])
def test_invalid_flags(extra):
    with pytest.raises(SystemExit):
        parse_args(BASE + extra.split())


def test_inline_devices_and_legacy_config(tmp_path):
    c = parse_args(BASE + "--devices 3,1,7 --batch-size 4 --joint-decode".split())
    assert c.dataset.split == "validation"
    assert c.model.devices == [3, 1, 7]
    assert c.inference.joint_decode and c.inference.batch_size == 4
    assert c.inference.imi["retrieval_budget"] == .1
    assert c.inference.imi["partition"] == "sequential_rope_pairs"
    for path in Path("configs/benchmarks").glob("*.json"):
        legacy = RunConfig.load(path)
        assert legacy.inference.batch_size == 1 and legacy.inference.mode == "quality"



def test_legacy_joint_and_relative_partition(tmp_path):
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(dict(
        model=dict(path="./weights", options={"joint_decode": True}),
        dataset=dict(name="ruler", task="qa_1", path="qa.jsonl"),
        inference=dict(imi=dict(partition="learned", partition_path="part.json")),
        output="out.jsonl")))
    cfg = RunConfig.load(config_path)
    assert cfg.inference.imi["partition_path"] == str(tmp_path / "part.json")
    assert cfg.inference.joint_decode and "joint_decode" not in cfg.model.options


def test_dp_runner_reuses_scheduler_and_closes_on_error(tmp_path, monkeypatch):
    import adaptive_imi
    from dataclasses import replace
    from types import SimpleNamespace

    transformers = pytest.importorskip("transformers")
    c = config(tmp_path, batch_size=2, joint_decode=True)
    c = replace(c, model=replace(c.model, device="cuda:0", devices=[2, 0]))
    events = []

    class Pool:
        def __init__(self, **kw):
            assert kw["devices"] == [2, 0] and kw["batch_size"] == 2 and kw["joint_decode"]
            assert "device" not in kw

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            events.append("close")

        def generate_rows(self, prompts, rows, params):
            events.append(len(rows))
            if len(rows) == 1:
                raise RuntimeError("worker error")
            answer = SimpleNamespace(text="A", token_ids=[0], finish_reason="stop")
            return [SimpleNamespace(prompt=p, prompt_token_ids=r, outputs=[answer])
                    for p, r in zip(prompts, rows, strict=True)]

    monkeypatch.setattr(adaptive_imi, "DataParallelLLM", Pool)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: Tokenizer())
    monkeypatch.setattr(transformers.AutoConfig, "from_pretrained",
                        lambda *a, **k: SimpleNamespace(max_position_embeddings=100))
    with pytest.raises(RuntimeError, match="worker error"):
        run(c)
    assert events == [4, 1, "close"]
    assert len(Path(c.output).read_text().splitlines()) == 4
    assert not Path(c.output + ".scores.json").exists()


@pytest.mark.parametrize("invalid", [{"sampling": {"max_token": 1}}, {"imi": {"budget": 1}},
                                     {"sampling": {"top_p": 2}}, {"imi": None}])
def test_invalid_nested_config_rejected_before_loading_weights(invalid):
    with pytest.raises(ValueError):
        RunConfig.from_dict(dict(dataset=dict(name="longbenchv2", path="rows.json"),
                                 model=dict(path="unused"), inference=invalid, output="out.jsonl"))
