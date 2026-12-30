import os
from types import SimpleNamespace

import pytest

from adaptive_imi import SamplingParams
from adaptive_imi.api.data_parallel import DataParallelLLM, _batches


class Replica:
    def __init__(self, device):
        assert device == "cuda:0"

    def generate(self, prompts, params):
        if "bad" in prompts:
            return []
        return [SimpleNamespace(prompt=p, gpu=os.environ["CUDA_VISIBLE_DEVICES"]) for p in prompts]


def test_partitions():
    for n in range(100):
        for width in (1, 2, 3, 4, 8, 16):
            parts = list(_batches(n, width, 3))
            assert [j for _, s in parts for j in range(s.start, s.stop)] == list(range(n))
            loads = [sum(s.stop - s.start for r, s in parts if r == i) for i in range(width)]
            assert max(loads) - min(loads) <= 1
            assert all(0 < s.stop - s.start <= 3 and i < width for i, s in parts)


def test_workers(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "5,2")
    params = SamplingParams()
    with DataParallelLLM(devices=[1, 0], batch_size=2, factory=Replica) as pool:
        prompts = list("abcdabc")
        out = pool.generate(prompts, params)
        assert [o.prompt for o in out] == prompts
        assert "".join(o.gpu for o in out) == "2255225"
        assert pool.generate("a", params, replicas=1)[0].gpu == "2"
        with pytest.raises(RuntimeError, match="missing"):
            pool.generate(["bad"], params)
    with pytest.raises(ValueError):
        pool.generate("a", params)
    for devices in [[], [1, 1], [-1], [2]]:
        with pytest.raises(ValueError):
            DataParallelLLM(devices=devices, batch_size=2)


def test_three_process_rotation(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-a,GPU-b,GPU-c")
    with DataParallelLLM(devices=[2, 0, 1], batch_size=2, factory=Replica) as pool:
        params = SamplingParams()
        prompts = list("abcdefghij")
        for width, expected in [(3, "ccaabbccab"), (2, "ccaaccaaca"), (1, "cccccccccc")]:
            out = pool.generate(prompts, params, replicas=width)
            assert [o.prompt for o in out] == prompts
            assert "".join(o.gpu[-1] for o in out) == expected


class TokenReplica:
    def __init__(self, device):
        self.engine = self

    def generate_rows(self, prompts, rows, params):
        return [SimpleNamespace(prompt=p, prompt_token_ids=r, gpu=os.environ["CUDA_VISIBLE_DEVICES"])
                for p, r in zip(prompts, rows, strict=True)]


def test_prepared_rows_mixed_lengths(monkeypatch):
    from adaptive_imi import DataParallelLLM
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "5,3,2")
    prompts = [str(i) for i in range(11)]
    rows = [[i] * (1 + i % 3) for i in range(11)]
    with DataParallelLLM(devices=[1, 0, 2], batch_size=2, factory=TokenReplica) as dp:
        outputs = dp.generate_rows(prompts, rows, SamplingParams())
        assert [o.prompt_token_ids for o in outputs] == rows
        assert [o.prompt for o in outputs] == prompts
        assert {o.gpu for o in outputs} == {"2", "3", "5"}
        with pytest.raises(ValueError):
            dp.generate_rows(prompts, rows[:-1], SamplingParams())
    with pytest.raises(ValueError):
        dp.generate_rows(prompts, rows, SamplingParams())
