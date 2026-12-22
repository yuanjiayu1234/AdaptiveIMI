"""CPU unit tests for asynchronous chunked generated-KV maintenance."""

from concurrent.futures import ThreadPoolExecutor
import threading
from types import SimpleNamespace

import pytest
import torch

from adaptive_imi import LLM, SamplingParams
from adaptive_imi.cache.decode import DecodeWorkspace
from adaptive_imi.cache.generated_maintenance import (
    GeneratedMaintenanceState,
    compute_delta_budget,
    compute_delta_total_pages,
)
from adaptive_imi.config.adaptive_imi import AdaptiveIMIConfig
from tests.fakes import FakeAttentionBackend, FakeModelAdapter


class _FakeGeneratedOps:
    def __init__(self, *, pack_gate: threading.Event | None = None) -> None:
        self.pack_gate = pack_gate
        self.route_calls = 0
        self.pack_calls = 0
        self.publish_calls = 0
        self.gather_calls = 0
        self.routed_chunks: list[torch.Tensor] = []

    def append_recent_inplace(
        self,
        current_keys,
        current_values,
        execution_keys,
        execution_values,
        prefix_length,
        counts,
        max_prefix,
    ) -> None:
        start = int(prefix_length.item())
        assert 0 <= start < max_prefix <= execution_keys.shape[1]
        execution_keys[:, start : start + 1].copy_(current_keys)
        execution_values[:, start : start + 1].copy_(current_values)
        counts.add_(1)
        prefix_length.add_(1)

    def route_generated_tokens(self, keys, centroids, centroid_mask, assignments, *, immediate_update=False):
        assert immediate_update is False
        self.route_calls += 1
        self.routed_chunks.append(keys.clone())
        # The CUDA router skips True entries. Cluster 2 is padding here.
        assert centroid_mask.tolist() == [[False, False, True], [False, False, True]]
        # Assign every token to cluster 0 deterministically.
        assignments.zero_()

    def pack_generated_pages(
        self,
        assignments,
        staging_keys,
        staging_values,
        page_keys,
        page_values,
        cluster_heads,
        cluster_tails,
        page_prev,
        page_sizes,
        next_pages,
        out_cluster_ids,
        out_cluster_heads,
        out_cluster_tails,
        out_page_ids,
        out_page_prev,
        out_page_sizes,
    ):
        if self.pack_gate is not None:
            self.pack_gate.wait(timeout=5.0)
        self.pack_calls += 1
        groups, tokens = assignments.shape
        for g in range(groups):
            page_id = int(next_pages[g].item())
            next_pages[g] = page_id + 1
            prev = int(cluster_tails[g, 0].item())
            cluster_tails[g, 0] = page_id
            page_prev[g, page_id] = prev
            page_sizes[g, page_id] = min(tokens, page_keys.shape[2])
            page_keys[g, page_id, : page_sizes[g, page_id]].copy_(staging_keys[g, : page_sizes[g, page_id]])
            page_values[g, page_id, : page_sizes[g, page_id]].copy_(staging_values[g, : page_sizes[g, page_id]])
            out_cluster_ids[g].fill_(-1)
            out_cluster_ids[g, 0] = 0
            out_cluster_tails[g, 0] = page_id
            out_page_ids[g, 0] = page_id
            out_page_prev[g, 0] = prev
            out_page_sizes[g, 0] = page_sizes[g, page_id]

    def publish_generated_commit(
        self,
        cluster_ids,
        cluster_tails_in,
        page_ids,
        page_prev_in,
        page_sizes_in,
        keys,
        assignments,
        cluster_tails_out,
        page_prev_out,
        page_sizes_out,
        centroids,
        effective_counts,
        *,
        metadata_only=False,
    ):
        assert metadata_only is False
        self.publish_calls += 1
        groups = cluster_ids.shape[0]
        for g in range(groups):
            cid = int(cluster_ids[g, 0].item())
            pid = int(page_ids[g, 0].item())
            cluster_tails_out[g, cid] = int(cluster_tails_in[g, 0].item())
            page_prev_out[g, pid] = int(page_prev_in[g, 0].item())
            page_sizes_out[g, pid] = int(page_sizes_in[g, 0].item())
            effective_counts[g, cid] += int(assignments.shape[1])
            centroids[g, cid] += 1.0

    def gather_selected(
        self,
        selected_clusters,
        cluster_tails,
        page_prev,
        page_sizes,
        page_keys,
        page_values,
        dst_keys,
        dst_values,
        valid_lengths,
        overflow_flags,
        pages_per_cluster,
        budget,
        *,
        include_delta_pages=False,
    ):
        assert include_delta_pages is True
        self.gather_calls += 1
        assert dst_keys.ndim == 3 and dst_values.shape == dst_keys.shape
        for g in range(dst_keys.shape[0]):
            tail = int(cluster_tails[g, 0].item())
            if tail >= 0:
                cnt = int(page_sizes[g, tail].item())
                pos = int(valid_lengths[g].item())
                dst_keys[g, pos : pos + cnt].copy_(page_keys[g, tail, :cnt])
                dst_values[g, pos : pos + cnt].copy_(page_values[g, tail, :cnt])
                valid_lengths[g] += cnt


def _make_state_and_workspace(*, static_tokens=2, spill_chunk=4, max_new_tokens=16, groups=2, head_dim=4):
    max_recent = 2 * spill_chunk
    delta_budget = compute_delta_budget(max_new_tokens=max_new_tokens, retrieval_budget=0.25, page_size=8)
    stride = static_tokens + max_recent + 4 + delta_budget + 1
    ek = torch.zeros((groups, stride, 1, head_dim), dtype=torch.bfloat16)
    ev = torch.zeros((groups, stride, 1, head_dim), dtype=torch.bfloat16)
    ek[:, :static_tokens] = 99.0
    ev[:, :static_tokens] = -99.0
    base = DecodeWorkspace(
        execution_keys=ek,
        execution_values=ev,
        valid_lengths=torch.zeros(groups, dtype=torch.int32),
        similarity=torch.empty((groups, 3), dtype=torch.float32),
        selected_clusters=torch.zeros((groups, 1), dtype=torch.int64),
        source_offsets=torch.empty((groups, 1), dtype=torch.int32),
        copy_sizes=torch.empty((groups, 1), dtype=torch.int32),
        destination_offsets=torch.empty((groups, 1), dtype=torch.int32),
        copy_counts=torch.empty((groups,), dtype=torch.int32),
        static_length=torch.tensor(static_tokens, dtype=torch.int32),
        prefix_length=torch.tensor(static_tokens, dtype=torch.int32),
        recent_counts=torch.zeros(groups, dtype=torch.int32),
        max_recent_tokens=max_recent,
        max_prefix_tokens=static_tokens + max_recent,
        retrieval_budget_tokens=4,
        selection_scratch=torch.empty((2, groups, 3), dtype=torch.int64),
        prompt_budgets=torch.full((groups,), 4, dtype=torch.int32),
        probe_limits=torch.full((groups,), 1, dtype=torch.int32),
    )
    workspace = SimpleNamespace(
        base=base,
        execution_keys=base.execution_keys,
        execution_values=base.execution_values,
        valid_lengths=base.valid_lengths,
        prefix_length=base.prefix_length,
        recent_counts=base.recent_counts,
    )
    index = SimpleNamespace(
        centroids=torch.zeros((groups, 3, head_dim), dtype=torch.float32),
        cluster_sizes=torch.tensor([[10, 5, 0], [8, 4, 0]], dtype=torch.int32),
        list_keys=torch.empty((groups, 1, 16, head_dim), dtype=torch.bfloat16),
    )
    executor = ThreadPoolExecutor(max_workers=1)
    state = GeneratedMaintenanceState.allocate(
        index=index,
        groups=groups,
        head_dim=head_dim,
        static_tokens=static_tokens,
        max_new_tokens=max_new_tokens,
        spill_chunk=spill_chunk,
        page_size=8,
        pages_per_cluster=2,
        retrieval_budget=0.25,
        maint_stream=None,
        executor=executor,
    )
    return state, workspace, base, index, executor


def test_config_validates_generated_spill_chunk():
    AdaptiveIMIConfig(generated_spill_chunk=64).validate()
    AdaptiveIMIConfig(generated_spill_chunk=None).validate()
    with pytest.raises(ValueError, match="generated_spill_chunk"):
        AdaptiveIMIConfig(generated_spill_chunk=0).validate()
    with pytest.raises(ValueError, match="generated_spill_chunk"):
        AdaptiveIMIConfig(generated_spill_chunk=-4).validate()


@torch.inference_mode()
@pytest.mark.parametrize("shared", [False, True])
def test_async_spill_commit_compaction_and_delta_gather(shared):
    gate = threading.Event()
    ops = _FakeGeneratedOps(pack_gate=gate)
    state, workspace, base, index, executor = _make_state_and_workspace(
        static_tokens=2, spill_chunk=4, max_new_tokens=16
    )
    if shared:
        base.private_prefix = tuple(t[:, :base.max_prefix_tokens].contiguous().clone()
                                    for t in (base.execution_keys, base.execution_values))
        # Simulate another layer overwriting the shared attention scratch.
        base.execution_keys.fill_(-123)
        base.execution_values.fill_(-456)
    try:
        # Steps 1..4 fill the first spill chunk (values 1..4).
        for step in range(1, 5):
            k = torch.full((1, 1, 2, 4), float(step), dtype=torch.bfloat16)
            v = torch.full((1, 1, 2, 4), float(-step), dtype=torch.bfloat16)
            base.append_recent(k, v, ops)
            state.on_decode_step(ops, workspace, index)

        assert ops.route_calls == 1
        assert ops.publish_calls == 0
        assert state.unspilled_tokens == 4
        assert int(base.prefix_length.item()) == 6

        # While chunk 1 is still packing in background, steps 5..6 write into
        # the second half of the active window without blocking.
        for step in (5, 6):
            k = torch.full((1, 1, 2, 4), float(step), dtype=torch.bfloat16)
            v = torch.full((1, 1, 2, 4), float(-step), dtype=torch.bfloat16)
            base.append_recent(k, v, ops)
            state.on_decode_step(ops, workspace, index)

        assert ops.publish_calls == 0
        assert state.unspilled_tokens == 6
        assert int(base.prefix_length.item()) == 8

        # Release background packer; step 7 triggers backpressure/commit,
        # publishes chunk 1, updates centroids/counts, and compacts tail (5, 6, 7).
        gate.set()
        k7 = torch.full((1, 1, 2, 4), 7.0, dtype=torch.bfloat16)
        v7 = torch.full((1, 1, 2, 4), -7.0, dtype=torch.bfloat16)
        base.append_recent(k7, v7, ops)
        state.on_decode_step(ops, workspace, index)

        assert ops.pack_calls == 1
        assert ops.publish_calls == 1
        assert state.unspilled_tokens == 3
        assert int(base.prefix_length.item()) == 5
        assert base.recent_counts.tolist() == [3, 3]
        assert base.recent_length == 3
        if shared:
            assert (base.execution_keys == -123).all()
            assert (base.execution_values == -456).all()
        base.stage_prefix()
        # Static prefix untouched; compacted tail holds tokens 5, 6, 7 in order.
        assert torch.all(base.execution_keys[:, :2] == 99.0)
        assert [float(base.execution_keys[0, 2 + i, 0, 0].item()) for i in range(3)] == [5.0, 6.0, 7.0]
        assert [float(base.execution_values[0, 2 + i, 0, 0].item()) for i in range(3)] == [-5.0, -6.0, -7.0]
        # Centroids and effective counts incremented by commit.
        assert state.dev_effective_counts[:, 0].tolist() == [14, 12]
        assert torch.all(index.centroids[:, 0] == 1.0)

        # Delta gather appends published chunk-1 tokens into execution buffer.
        base.valid_lengths.fill_(5)
        state.gather_delta_pages(ops, workspace, base.selected_clusters)
        assert ops.gather_calls == 1
        assert base.valid_lengths.tolist() == [9, 9]
        assert [float(base.execution_keys[0, 5 + i, 0, 0].item()) for i in range(4)] == [1.0, 2.0, 3.0, 4.0]
    finally:
        gate.set()
        state.close()
        executor.shutdown(wait=True)


def test_compute_delta_total_pages_bounds():
    assert compute_delta_total_pages(max_new_tokens=512, n_clusters=1024, page_size=8) == 512
    assert compute_delta_total_pages(max_new_tokens=4096, n_clusters=64, page_size=8) == 64 + 504


def test_engine_calls_after_decode_step_once_per_decode_step():
    class _HookBackend(FakeAttentionBackend):
        def __init__(self) -> None:
            super().__init__()
            self.after_steps = 0

        def after_decode_step(self, session) -> None:
            self.after_steps += 1

    backend = _HookBackend()
    llm = LLM(model_adapter=FakeModelAdapter(), backend=backend, device="cpu")
    outputs = llm.generate(["hello"], SamplingParams(max_tokens=5, ignore_eos=True))
    assert len(outputs[0].outputs[0].token_ids) == 5
    # Token 1 comes from prefill; tokens 2..5 are 4 decode steps.
    assert backend.after_steps == 4


def test_after_decode_uses_real_kernel_bundle_field():
    from unittest.mock import Mock

    from adaptive_imi.attention.adaptive_imi import AdaptiveIMIAttentionBackend, AdaptiveIMISession
    from adaptive_imi.kernels.bundle import KernelBundle

    ops = object()
    bundle = KernelBundle(model=None, attention=None, sampling=None, adaptive_imi=ops)
    workspace = SimpleNamespace(generated_maintenance=Mock())
    index = object()
    cache = SimpleNamespace(
        has_generated_maintenance=True,
        model_config=SimpleNamespace(num_layers=1),
        cache_aware_workspace=lambda layer: workspace,
        layer_index=lambda layer: index,
    )
    session = AdaptiveIMISession(cache=cache, kernels=bundle)
    AdaptiveIMIAttentionBackend(AdaptiveIMIConfig()).after_decode_step(session)
    workspace.generated_maintenance.on_decode_step.assert_called_once_with(ops, workspace, index)


@pytest.mark.parametrize("fixed, expected", [(True, 7), (False, 5)])
def test_commit_schedule_with_ready_worker(fixed, expected):
    ops = _FakeGeneratedOps()
    state, workspace, base, index, executor = _make_state_and_workspace()
    state.fixed_commit = fixed
    try:
        for step in range(1, expected + 1):
            k = torch.full((1, 1, 2, 4), float(step), dtype=torch.bfloat16)
            base.append_recent(k, -k, ops)
            state.on_decode_step(ops, workspace, index)
            if step == 4:
                state._in_flight.result(timeout=5)
            assert ops.publish_calls == int(step == expected)
        assert state.unspilled_tokens == expected - 4
    finally:
        state.close()
        executor.shutdown()


@pytest.mark.parametrize("page_size", [1, 2, 8])
def test_delta_capacity_matches_worst_cluster_distribution(page_size):
    from itertools import product

    for clusters in range(1, 5):
        worst = {}
        for counts in product(range(13), repeat=clusters):
            tokens = sum(counts)
            if 1 <= tokens <= 12:
                used = sum((n + page_size - 1) // page_size for n in counts)
                worst[tokens] = max(worst.get(tokens, 0), used)
        for tokens, pages in worst.items():
            assert compute_delta_total_pages(
                max_new_tokens=tokens, n_clusters=clusters, page_size=page_size
            ) == pages


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA pinned memory")
def test_native_packer_fills_exact_capacity_across_spills():
    from adaptive_imi.kernels.native import load_retrieval

    pack = load_retrieval().pack_generated_pages
    pages = compute_delta_total_pages(max_new_tokens=16, n_clusters=8, page_size=8)
    assert pages == 9

    def metadata(width, value):
        return torch.full((1, width), value, dtype=torch.int32, pin_memory=True)

    assignments = metadata(8, 0)
    staging = torch.ones((1, 8, 128), dtype=torch.bfloat16, pin_memory=True)
    keys = torch.empty((1, pages, 8, 128), dtype=staging.dtype, pin_memory=True)
    values = torch.empty_like(keys, pin_memory=True)
    heads, tails = metadata(8, -1), metadata(8, -1)
    prev, sizes = metadata(pages, -1), metadata(pages, 0)
    next_page = metadata(1, 0).view(1)
    outputs = [metadata(8, -1) for _ in range(6)]
    for ids in (torch.arange(8), torch.zeros(8)):
        assignments.copy_(ids)
        pack(assignments, staging, staging, keys, values, heads, tails,
             prev, sizes, next_page, *outputs)
    assert next_page.item() == pages
    assert sizes.tolist() == [[8] + [1] * 8]
    assert tails[0, 0].item() == pages - 1
    assert prev[0, -1].item() == 0
