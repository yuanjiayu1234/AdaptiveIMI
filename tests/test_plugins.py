"""Plugin discovery, failure isolation and replication contracts."""
import json
import os
from types import SimpleNamespace

import pytest
import torch

from adaptive_imi import DataParallelLLM, SamplingParams, load_plugins
from adaptive_imi.benchmarks import DatasetRegistry
from adaptive_imi.benchmarks.__main__ import parse_args
from adaptive_imi.benchmarks.runner import run
from adaptive_imi.models import ModelRegistry

MODEL = "examples.plugins.dense_mistral"
DATA = "examples.plugins.exact_match"


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    import adaptive_imi.plugins as plugins
    monkeypatch.delenv("ADAPTIVE_IMI_PLUGINS", raising=False)
    monkeypatch.setattr(plugins, "_loaded", {})
    monkeypatch.setattr(ModelRegistry, "_adapters", {})
    monkeypatch.setattr(DatasetRegistry, "_custom", {})


def test_cli_and_environment(monkeypatch, capsys, tmp_path):
    monkeypatch.setenv("ADAPTIVE_IMI_PLUGINS", DATA)
    assert parse_args(["--plugin", MODEL, "--list-models", "--list-datasets"]) is None
    output = capsys.readouterr().out.splitlines()
    assert output.count("mistral") == output.count("exact_match") == 1
    assert load_plugins(DATA, MODEL) == (DATA, MODEL)
    adapter = DatasetRegistry.create("exact_match")
    item = adapter.parse({"prompt": "Question", "answers": ["yes", "Y"]}, 7)
    assert adapter.score(" Y ", item) == 1 and adapter.score("y", item) == 0
    assert adapter.aggregate([1, 0], [item, item])["overall"] == 50
    with pytest.raises(ValueError):
        adapter.parse({"prompt": "q", "answers": "yes"}, 1)
    with pytest.raises(ValueError, match="sliding_window"):
        ModelRegistry._adapters["mistral"](SimpleNamespace(config=SimpleNamespace(sliding_window=4)))
    path = tmp_path / "run.json"
    path.write_text(json.dumps(dict(dataset=dict(name="exact_match", path="rows.jsonl"),
                                    model=dict(path="./model"), output="out.jsonl")))
    assert parse_args(["--plugin", DATA, "--config", str(path)]).dataset.name == "exact_match"


def test_external_module_and_conflict(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(tmp_path))
    (tmp_path / "collision_example.py").write_text(
        "from adaptive_imi.models import ModelRegistry\n"
        "from adaptive_imi.benchmarks import DatasetRegistry\n"
        "def register():\n"
        "    DatasetRegistry.register('accidental')(object)\n"
        "    ModelRegistry.register('llama')(object)\n")
    with pytest.raises(ValueError, match="already registered"):
        load_plugins("collision_example")
    assert "accidental" not in DatasetRegistry.names() and not ModelRegistry._adapters
    for name in ("../bad.py", "missing_module_123456", "examples.plugins"):
        with pytest.raises(ValueError):
            load_plugins(name)


class Replica:
    def __init__(self, device):
        assert "mistral" in ModelRegistry.names()
        assert "exact_match" in DatasetRegistry.names()
        self.engine = self

    def generate_rows(self, prompts, rows, params):
        return [SimpleNamespace(prompt=p, prompt_token_ids=r, gpu=os.environ["CUDA_VISIBLE_DEVICES"])
                for p, r in zip(prompts, rows, strict=True)]


def test_cli_plugins_reach_three_spawned_workers(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "7,2,4")
    parse_args(["--plugin", MODEL, "--plugin", DATA, "--list-datasets"])
    with DataParallelLLM(devices=[2, 0, 1], batch_size=2, factory=Replica) as pool:
        rows = [[i] * (1 + i % 4) for i in range(13)]
        outputs = pool.generate_rows(list(map(str, range(13))), rows, SamplingParams())
    assert [o.prompt_token_ids for o in outputs] == rows
    assert {o.gpu for o in outputs} == {"7", "2", "4"}


@pytest.mark.parametrize("devices", ["0", "0,1"])
def test_plugin_inference(tmp_path, devices):
    if torch.cuda.device_count() < len(devices.split(",")):
        pytest.skip("requires the requested visible GPUs")
    from tests.test_benchmark_models_cuda import build_fixture
    build_fixture(tmp_path, "mistral")
    path = tmp_path / "rows.jsonl"
    path.write_text("".join(json.dumps(dict(prompt="x " * n, answers=["A"])) + "\n"
                            for n in (2100, 2150, 2100, 2200, 2300)))
    hashes = []
    for method in ("full", "adaptive_imi"):
        out = tmp_path / (method + ".jsonl")
        args = ["--plugin", MODEL, "--plugin", DATA, "--dataset", "exact_match",
                "--model", str(tmp_path / "model"), "--input", str(path), "--output", str(out),
                "--devices", devices, "--batch-size", "2", "--max-tokens", "4",
                "--method", method, "--joint-decode"]
        assert run(parse_args(args))["samples"] == 5
        rows = [json.loads(s) for s in out.read_text().splitlines()]
        assert [r["id"] for r in rows] == list("01234")
        assert [r["wave_size"] for r in rows] == ([2, 2, 2, 2, 1] if devices == "0" else [4]*4 + [1])
        hashes.append([r["prompt_sha256"] for r in rows])
    assert hashes[0] == hashes[1]



@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_plugin_worker_matches_reference(tmp_path):
    from tests.test_benchmark_models_cuda import build_fixture
    from transformers import AutoModelForCausalLM

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        build_fixture(tmp_path, "mistral")
    path = str(tmp_path / "model")
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16).eval().cuda()
    rows = [[1, 2, 1], [2, 2], [1, 1]]
    with torch.inference_mode():
        expected = [model(torch.tensor([row], device="cuda")).logits[0, -1].argmax().item()
                    for row in rows]
    del model
    load_plugins(MODEL)
    with DataParallelLLM(model=path, devices=[0], batch_size=2, attention_backend="full",
                         local_files_only=True, dtype=torch.bfloat16) as pool:
        results = pool.generate_rows(["a", "b", "c"], rows, SamplingParams(max_tokens=1))
    assert [r.outputs[0].token_ids[0] for r in results] == expected
