"""Device-local capacity boundaries and native decode equivalence."""
from types import SimpleNamespace

import pytest
import torch

from adaptive_imi import AdaptiveIMIConfig, LLM, SamplingParams
from adaptive_imi.cache.adaptive_imi import plan_storage
from adaptive_imi.cache.capacity import CachePlan, resident_fits


def allocation(free, shared=False):
    return CachePlan(1, 1, 1, free, 100, 200, 10), shared


def test_joint_reservation_counts_workspace_per_session_and_reserve_once():
    unit = 2 << 20
    sizes = [unit, 1, unit + 1, 1]
    boundary = 500 + 5 * unit
    assert resident_fits([allocation(boundary)] * 2, sizes)
    assert not resident_fits([allocation(boundary - 1)] * 2, sizes)
    assert not resident_fits([allocation(boundary, True)], sizes)


@pytest.mark.parametrize("options", [dict(cache_pages=1), dict(cache_memory_bytes=2**40)])
def test_explicit_page_configuration_keeps_offload(options):
    cache = SimpleNamespace(imi_config=AdaptiveIMIConfig(**options))
    assert plan_storage([cache], lambda: [allocation(2**40)], True)[1] is None


@pytest.mark.parametrize("failure", ["oom", "lost_headroom", "success"])
def test_all_or_nothing_reservation(monkeypatch, failure):
    index = SimpleNamespace(list_keys=torch.ones(1), list_values=torch.ones(1))
    cfg = AdaptiveIMIConfig(cache_reserve_bytes=100)
    caches = [SimpleNamespace(_layer_indices=[index], device="cuda:3", imi_config=cfg)
              for _ in range(2)]
    calls = []

    def allocate(tensor, device):
        calls.append(device)
        if failure == "oom" and len(calls) == 3:
            raise torch.cuda.OutOfMemoryError()
        return torch.zeros_like(tensor)

    def memory(device):
        assert device == "cuda:3"
        return (499 if failure == "lost_headroom" else 500), 2**40

    monkeypatch.setattr(torch, "empty_like", allocate)
    monkeypatch.setattr(torch.cuda, "mem_get_info", memory)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    snapshots = iter([2**40, 500])
    plans, result = plan_storage(caches, lambda: [allocation(next(snapshots))] * 2, True)
    assert plans[0][0].free_bytes == (2**40 if failure == "success" else 500)
    assert (result is not None) == (failure == "success")
    assert calls == ["cuda:3"] * (3 if failure == "oom" else 4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("arch", ["llama", "qwen2", "qwen3"])
def test_joint_decode_resident_and_paged_match(tmp_path, arch):
    from tests.test_benchmark_models_cuda import build_fixture

    build_fixture(tmp_path, arch)
    model = LLM(model=str(tmp_path / "model"), device="cuda:0", dtype=torch.bfloat16,
                joint_decode=True, local_files_only=True, attention_backend="adaptive_imi")
    engine = model.engine
    rows = [[1, 2] * 1050, [2, 1] * 1100, [2, 1] * 1050]
    params = SamplingParams(max_tokens=16, temperature=0, ignore_eos=True)
    decode = engine._decode
    seen = []

    def observe(sessions, *args, **kwargs):
        seen.append([s.cache.cache_plan.resident_bytes > 0 for s in sessions])
        return decode(sessions, *args, **kwargs)

    engine._decode = observe
    outputs = []
    for pages in (None, 8):
        engine.attention_backend.config = AdaptiveIMIConfig(
            retrieval_budget=0.10, cache_pages=pages, partition="sequential_rope_pairs",
            candidate_mode="all", k_policy="adaptive")
        result = engine.generate_rows(["a", "b", "c"], rows, params)
        outputs.append([r.outputs[0].token_ids for r in result])
    assert seen == [[True, True], [False, False]]
    assert outputs[0] == outputs[1]


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="multiple visible GPUs required")
def test_replica_storage_equivalence(tmp_path):
    from adaptive_imi import DataParallelLLM
    from tests.test_benchmark_models_cuda import build_fixture

    build_fixture(tmp_path, "llama")
    devices = list(range(torch.cuda.device_count()))
    rows = [[1, 2] * (1040 + i) for i in range(2 * len(devices) + 1)]
    labels = [str(i) for i in range(len(rows))]
    params = SamplingParams(max_tokens=16, temperature=0, ignore_eos=True)
    outputs = []
    for pages in (None, 8):
        pool = DataParallelLLM(
            devices=devices, batch_size=2, model=str(tmp_path / "model"),
            dtype=torch.bfloat16, joint_decode=True, local_files_only=True,
            attention_backend="adaptive_imi",
            imi_config=AdaptiveIMIConfig(retrieval_budget=0.10, cache_pages=pages),
        )
        try:
            results = pool.generate_rows(labels, rows, params)
            assert [r.prompt for r in results] == labels
            outputs.append([r.outputs[0].token_ids for r in results])
        finally:
            pool.close()
    assert outputs[0] == outputs[1]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_resident_gather_order_padding_and_prefix(dtype):
    from adaptive_imi.cache.decode import ResidentWorkspace
    from adaptive_imi.kernels.native_adaptive_imi_ops import NativeAdaptiveIMIOps

    # Include an empty row, a partial row and more than 64 descriptors.
    counts = [0, 2, 65]
    sizes = [1, 17] + [1] * 63
    n, groups, probes = sum(sizes), len(counts), len(sizes)
    prefix, stride = 3, n + 4

    def ints(*shape):
        return torch.empty(*shape, device="cuda", dtype=torch.int32)

    def kv(tokens):
        return torch.zeros(groups, tokens, 1, 128, device="cuda", dtype=dtype)

    lengths = torch.tensor(sizes + [0], dtype=torch.int32, device="cuda").repeat(groups, 1)
    index = SimpleNamespace(cluster_sizes=lengths,
                            cluster_offsets=lengths.cumsum(1, dtype=torch.int32) - lengths)
    selected = torch.tensor([list(reversed(range(c))) + [probes] * (probes - c)
                             for c in counts], device="cuda", dtype=torch.long)
    w = SimpleNamespace(groups=groups, nprobe=probes, execution_stride=stride,
                        execution_keys=kv(stride), execution_values=kv(stride),
                        prefix_length=ints(1).fill_(prefix), valid_lengths=ints(groups),
                        source_offsets=ints(groups, probes), copy_sizes=ints(groups, probes),
                        destination_offsets=ints(groups, probes), copy_counts=ints(groups))
    keys = kv(n).normal_()
    source = keys.view(1, groups, n, 128)  # index layout is BHTD
    resident = ResidentWorkspace(w, source, -source)
    resident.gather(NativeAdaptiveIMIOps(), index, selected, lambda _: None)
    expected = kv(stride)
    for row, count in enumerate(counts):
        if count:
            parts = keys[row].split(sizes)
            expected[row, prefix:prefix + sum(sizes[:count])] = torch.cat(parts[:count][::-1])
    assert w.valid_lengths.tolist() == [0, 18, n]
    assert torch.equal(expected, w.execution_keys)
    assert torch.equal(-expected, w.execution_values)
