"""Native cache plan, gather, and promotion integration test."""

import importlib.util
import os
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from adaptive_imi.attention.adaptive_imi import AdaptiveIMIAttentionBackend
from adaptive_imi.kernels.native import load_gather, load_index_builder
from adaptive_imi.config.adaptive_imi import AdaptiveIMIConfig
from adaptive_imi.config.model import ModelConfig
from adaptive_imi.config.request import RequestContext
from adaptive_imi.index.layout import PrefillLayout
from adaptive_imi.index.metadata import LayerIndex
from adaptive_imi.index.native_builder import NativeGpuIMIIndexBuilder
from adaptive_imi.index.partition import build_sequential_rope_partition
from adaptive_imi.kernels.bundle import KernelBundle
from adaptive_imi.kernels.attention_registry import AttentionOpsRegistry
from adaptive_imi.kernels.capabilities import KernelCapabilities
from adaptive_imi.kernels.native_adaptive_imi_ops import NativeAdaptiveIMIOps
from tests.fakes import FakeIndexTicket, build_native_layer


class _SearchOps:
    """Deterministic cluster selection; all cache operations remain native."""

    @staticmethod
    def fused_query_group_similarities(query_grouped, centroids, output):
        output[:, 0] = query_grouped[:, 0, 0]
        output[:, 1] = -query_grouped[:, 0, 0]
        output[:, 2] = 0.5 - query_grouped[:, 0, 0].abs()
        output[:, 3] = float("-inf")
        return output



class _IndexBuilder:
    def __init__(self, sizes=(8, 8, 8)):
        self.sizes = sizes

    def enqueue_layer(self, *, key, value, layout, config):
        index = self._build(key, value, layout, config)
        return FakeIndexTicket(lambda: index)

    def _build(self, key, value, layout, config):
        middle = slice(layout.middle_start, layout.sequence_length - layout.static_suffix_tokens)
        source_keys = key[:, middle].transpose(1, 2)
        list_keys, list_values = config.output_leases.allocate(source_keys.shape, key.dtype, key.device)
        list_keys.copy_(source_keys)
        list_values.copy_(value[:, middle].transpose(1, 2))
        device = key.device
        rows = key.shape[0] * key.shape[2]
        assert sum(self.sizes) == layout.middle_length
        sizes = torch.tensor([*self.sizes, 0], dtype=torch.int32, device=device).repeat(rows, 1)
        offsets = torch.tensor(
            [0, *torch.tensor(self.sizes).cumsum(0).tolist(), layout.middle_length],
            dtype=torch.int32,
            device=device,
        ).repeat(rows, 1)
        return LayerIndex(
            list_keys=list_keys,
            list_values=list_values,
            centroids=torch.zeros((rows, 4, 128), dtype=torch.float32, device=device),
            cluster_sizes=sizes,
            cluster_offsets=offsets,
            cluster_counts=torch.full((rows,), 3, dtype=torch.int32, device=device),
            token_counts=torch.full((rows,), layout.middle_length, dtype=torch.int32, device=device),
            token_ids_by_cluster=torch.arange(
                layout.middle_length, dtype=torch.int32, device=device
            ).view(1, -1).repeat(rows, 1),
            centroid_mask=torch.tensor(
                [[False, False, False, True]] * rows, device=device
            ),
        )


class _Attention:
    capabilities = KernelCapabilities(name="test-attention")

    @staticmethod
    def prefill(query, key, value, *, causal):
        return query

    @staticmethod
    def decode(query, key, value, key_cache, value_cache, cache_seqlens):
        return query


class _RecordingAttention(_Attention):
    def decode(self, query, key, value, key_cache, value_cache, cache_seqlens):
        # append_recent reuses the first retrieved position after attention.
        self.keys = key_cache.clone()
        self.values = value_cache.clone()
        return query


class _Ops:
    capabilities = KernelCapabilities(name="test-ops")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA driver is unavailable")
@pytest.mark.parametrize("k_values", [(2,)*8, (1,)*8, (2,2,1,1,1,1,1,1), (3,2,2,1,1,1,1,1)])
def test_native_index_builder_preserves_reordered_kv_and_padding(k_values):
    torch.manual_seed(7)
    key = torch.randn((1, 66, 1, 16), device="cuda:0", dtype=torch.float16)
    value = key + 1
    layout = PrefillLayout.from_kv(
        key, static_prefix_tokens=1, static_suffix_tokens=1, token_counts=[66]
    )
    index = build_native_layer(
        NativeGpuIMIIndexBuilder(),
        key=key, value=value, layout=layout,
        partition_spec=build_sequential_rope_partition(kv_heads=1, head_dim=16),
        target_cluster_size=16, kmeans_iters=2, explicit_k_values=k_values,
    )
    torch.cuda.synchronize()

    assert index.list_keys.is_pinned()
    assert index.list_values.is_pinned()
    assert index.cluster_offsets.shape[1] == index.cluster_sizes.shape[1] + 1
    assert index.cluster_sizes[0, -1].item() == 0
    assert index.centroid_mask[0, -1].item()
    assert index.cluster_sizes[0].sum().item() == 64
    assert index.cluster_offsets[0, -1].item() == 64
    token_ids = index.token_ids_by_cluster[0].cpu().long()
    torch.testing.assert_close(index.list_keys[0, 0], key[0, 1:65, 0].cpu()[token_ids])
    torch.testing.assert_close(index.list_values[0, 0], value[0, 1:65, 0].cpu()[token_ids])


def _native_bundle(index_builder, attention=None):
    copy_module = load_gather()
    return KernelBundle(
        model=_Ops(), attention=attention or AttentionOpsRegistry().create("fa2"), sampling=_Ops(),
        adaptive_imi=NativeAdaptiveIMIOps(gpu_module=_SearchOps(), copy_module=copy_module),
        index_builder=index_builder,
    )


_MODEL = ModelConfig(
    model_type="test", num_layers=1, hidden_size=256,
    num_attention_heads=2, num_key_value_heads=1,
    head_dim=128, vocab_size=32,
)


def _dense_reference(query, keys, values):
    return F.scaled_dot_product_attention(
        query.transpose(1, 2),
        keys.transpose(1, 2).repeat_interleave(2, dim=1),
        values.transpose(1, 2).repeat_interleave(2, dim=1),
        is_causal=False,
    ).transpose(1, 2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA driver is unavailable")
def test_native_cache_miss_hit_and_eviction():
    attention = _RecordingAttention()
    backend = AdaptiveIMIAttentionBackend(
        AdaptiveIMIConfig(min_sparse_context_length=0,
            retrieval_budget=0.4, cache_pages=2, page_size=8,
            pages_per_cluster=1,
            static_prefix_tokens=1, static_suffix_tokens=1,
            partition="sequential_rope_pairs",
        ),
        kernels=_native_bundle(_IndexBuilder(), attention),
    )
    request = RequestContext(
        batch_size=1, input_lengths=(26,), max_model_len=32,
        max_new_tokens=6, device="cuda:0",
    )
    session = backend.create_session(_MODEL, request)
    try:
        key = torch.arange(26 * 128, device="cuda:0", dtype=torch.float16).view(1, 26, 1, 128)
        value = key + 1
        # The all-zero last prompt query ranks cluster 2 first, so capture warms it.
        backend.forward_prefill(
            torch.zeros((1, 26, 2, 128), device="cuda:0", dtype=torch.float16),
            key, value, layer_idx=0, session=session,
        )
        backend.finalize_prefill(session)
        backend.prepare_decode(session)
        workspace = session.cache.cache_aware_workspace(0)
        current = torch.zeros((1, 1, 1, 128), device="cuda:0", dtype=torch.float16)

        def decode(sign, expected_misses, expected_hits, cluster):
            query = torch.full((1, 1, 2, 128), sign, device="cuda:0", dtype=torch.float16)
            start = 2 + workspace.recent_length
            backend.forward_decode(query, current, current, layer_idx=0, session=session)
            torch.cuda.synchronize()
            assert workspace.miss_counts.tolist() == [expected_misses]
            assert workspace.hit_counts.tolist() == [expected_hits]
            assert workspace.valid_lengths.tolist() == [10 + workspace.recent_length - 1]
            torch.testing.assert_close(
                attention.keys[0, start:start + 8, 0],
                key[0, 1 + 8 * cluster:1 + 8 * (cluster + 1), 0],
            )

            torch.testing.assert_close(
                attention.values[0, start:start + 8, 0],
                value[0, 1 + 8 * cluster:1 + 8 * (cluster + 1), 0],
            )
            torch.testing.assert_close(workspace.execution_keys[0, start, 0], current[0, 0, 0])
            torch.testing.assert_close(workspace.execution_values[0, start, 0], current[0, 0, 0])

        # One hot and one cold page: a hit moves a cluster to hot, a miss
        # replaces the cold page.
        decode(0, 0, 1, 2)
        decode(1, 1, 0, 0)
        decode(1, 0, 1, 0)
        decode(-1, 1, 0, 1)
        decode(0, 1, 0, 2)
        decode(-1, 1, 0, 1)
    finally:
        backend.close_session(session)
    assert backend.host_pool.stats()["active_bytes"] == 0
    assert backend.host_pool.stats()["allocations"] == 1
    assert backend.clear_host_pool() > 0
    assert backend.host_pool.stats()["owned_bytes"] == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA driver is unavailable")
@pytest.mark.parametrize("direct", [True, False])
def test_native_cache_multibatch_heads_and_partial_pages(direct):
    cluster_starts = (0, 9, 17)
    cluster_sizes = (9, 8, 7)
    cluster_pages = (2, 1, 1)
    kernels = _native_bundle(_IndexBuilder(sizes=cluster_sizes), _RecordingAttention())
    assert kernels.adaptive_imi.supports_direct_pages
    if not direct:
        kernels.adaptive_imi.supports_direct_pages = False
    attention = kernels.attention
    backend = AdaptiveIMIAttentionBackend(
        AdaptiveIMIConfig(min_sparse_context_length=0,
            retrieval_budget=0.4, cache_pages=4, page_size=8,
            pages_per_cluster=2, static_prefix_tokens=1,
            static_suffix_tokens=1, partition="sequential_rope_pairs",
        ),
        kernels=kernels,
    )
    model = ModelConfig(
        model_type="test", num_layers=1, hidden_size=512,
        num_attention_heads=4, num_key_value_heads=2,
        head_dim=128, vocab_size=32,
    )
    request = RequestContext(
        batch_size=2, input_lengths=(26, 26), max_model_len=28,
        max_new_tokens=2, device="cuda:0",
    )

    def query_for(signs):
        signs = torch.tensor(signs, device="cuda:0")
        query = signs.repeat_interleave(2, dim=1).view(2, 1, 4, 1)
        return query.expand(2, 1, 4, 128).to(dtype=torch.float16).contiguous()

    session = backend.create_session(model, request)
    try:
        key = torch.arange(
            2 * 26 * 2 * 128, device="cuda:0", dtype=torch.float16
        ).view(2, 26, 2, 128)
        value = key + 1
        # Rows are (batch, kv head); signs 1, -1, 0 select clusters 0, 1, 2.
        first = (0, 1, 2, 0)
        second = (1, 2, 0, 1)
        prompt_query = torch.zeros((2, 26, 4, 128), device="cuda:0", dtype=torch.float16)
        prompt_query[:, -1:] = query_for([[1, -1], [0, 1]])
        backend.forward_prefill(prompt_query, key, value, layer_idx=0, session=session)
        backend.finalize_prefill(session)
        backend.prepare_decode(session)
        workspace = session.cache.cache_aware_workspace(0)
        assert (workspace.hash_keys.size(1) == 0) == direct
        current = torch.zeros((2, 1, 2, 128), device="cuda:0", dtype=torch.float16)

        def source(row, cluster):
            batch, head = divmod(row, 2)
            start = 1 + cluster_starts[cluster]
            return batch, head, start

        def check_resident(row, clusters):
            slots = workspace.slot_keys[row].tolist()
            pages = 0
            for cluster in clusters:
                batch, head, start = source(row, cluster)
                for page in range(cluster_pages[cluster]):
                    page_key = (cluster << 32) | page
                    assert slots.count(page_key) == 1
                    slot = slots.index(page_key)
                    page_size = min(8, cluster_sizes[cluster] - page * 8)
                    source_page = slice(start + page * 8, start + page * 8 + page_size)
                    torch.testing.assert_close(
                        workspace.cache_keys[row, slot, :page_size, 0], key[batch, source_page, head])
                    torch.testing.assert_close(
                        workspace.cache_values[row, slot, :page_size, 0], value[batch, source_page, head])
                    if direct:
                        pos = cluster + cluster_starts[cluster] // 8 + page
                    else:
                        positions = (workspace.hash_keys[row] == page_key).nonzero().view(-1)
                        assert positions.numel() == 1
                        pos = positions[0]
                    assert workspace.hash_values[row, pos].item() == slot
                    pages += 1
            assert sum(slot_key >= 0 for slot_key in slots) == pages
            assert workspace.free_counts[row].item() == workspace.cache_pages - pages
            assert (workspace.hot_pages[row] + workspace.cold_pages[row]).item() == pages

        def check_execution(selected, step):
            assert workspace.valid_lengths.tolist() == [
                2 + cluster_sizes[cluster] + step for cluster in selected
            ]
            for row, cluster in enumerate(selected):
                batch, head, start = source(row, cluster)
                size = cluster_sizes[cluster]
                retrieved = slice(2 + step, 2 + step + size)
                torch.testing.assert_close(
                    attention.keys[row, retrieved, 0], key[batch, start:start + size, head])
                torch.testing.assert_close(
                    attention.values[row, retrieved, 0], value[batch, start:start + size, head])

                torch.testing.assert_close(workspace.execution_keys[row, 2 + step, 0], current[batch, 0, head])
                torch.testing.assert_close(workspace.execution_values[row, 2 + step, 0], current[batch, 0, head])

        # Capture admitted the pages the last prompt query selected.
        torch.cuda.synchronize()
        for row, cluster in enumerate(first):
            check_resident(row, [cluster])

        backend.forward_decode(query_for([[1, -1], [0, 1]]), current, current, layer_idx=0, session=session)
        torch.cuda.synchronize()
        assert workspace.miss_counts.tolist() == [0] * 4
        assert workspace.hit_counts.tolist() == [cluster_pages[cluster] for cluster in first]
        check_execution(first, 0)
        for row, cluster in enumerate(first):
            check_resident(row, [cluster])

        backend.forward_decode(query_for([[-1, 0], [1, -1]]), current, current, layer_idx=0, session=session)
        torch.cuda.synchronize()
        assert workspace.miss_counts.tolist() == [cluster_pages[cluster] for cluster in second]
        assert workspace.hit_counts.tolist() == [0] * 4
        check_execution(second, 1)
        for row in range(4):
            check_resident(row, [first[row], second[row]])
    finally:
        backend.close_session(session)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA driver is unavailable")
def test_native_cache_flash_attention_matches_dense_reference():
    torch.manual_seed(11)
    copy_path = os.environ.get("ADAPTIVEIMI_TEST_COPY_EXTENSION")
    if copy_path:
        module_name = Path(copy_path).stem
        spec = importlib.util.spec_from_file_location(module_name, copy_path)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"cannot load test Copy extension: {copy_path}")
        copy_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(copy_module)
    else:
        copy_module = load_gather()
    adaptive_ops = NativeAdaptiveIMIOps(gpu_module=_SearchOps(), copy_module=copy_module)
    bundle = KernelBundle(
        model=_Ops(), attention=AttentionOpsRegistry().create("fa2"), sampling=_Ops(),
        adaptive_imi=adaptive_ops, index_builder=_IndexBuilder(),
    )
    backend = AdaptiveIMIAttentionBackend(
        AdaptiveIMIConfig(min_sparse_context_length=0,
            retrieval_budget=0.4, cache_pages=2, page_size=8,
            pages_per_cluster=1, static_prefix_tokens=1,
            static_suffix_tokens=1, partition="sequential_rope_pairs",
        ),
        kernels=bundle,
    )
    request = RequestContext(
        batch_size=1, input_lengths=(26,), max_model_len=100,
        max_new_tokens=65, device="cuda:0",
    )
    session = backend.create_session(_MODEL, request)
    try:
        key = torch.randn((1, 26, 1, 128), device="cuda:0", dtype=torch.float16)
        value = torch.randn_like(key)
        backend.forward_prefill(
            torch.randn((1, 26, 2, 128), device="cuda:0", dtype=torch.float16),
            key, value, layer_idx=0, session=session,
        )
        backend.finalize_prefill(session)
        backend.prepare_decode(session)
        static_key = torch.cat((key[:, :1], key[:, -1:]), dim=1)
        static_value = torch.cat((value[:, :1], value[:, -1:]), dim=1)
        recent_keys = []
        recent_values = []

        for step in range(65):
            query = torch.randn((1, 1, 2, 128), device="cuda:0", dtype=torch.float16)
            query[0, 0, 0, 0] = 1 if step % 3 else -1
            selected_key = key[:, 1:9] if step % 3 else key[:, 9:17]
            selected_value = value[:, 1:9] if step % 3 else value[:, 9:17]
            current_key = torch.randn((1, 1, 1, 128), device="cuda:0", dtype=torch.float16)
            current_value = torch.randn_like(current_key)
            output = backend.forward_decode(
                query, current_key, current_value, layer_idx=0, session=session
            )
            expected = _dense_reference(
                query,
                torch.cat((static_key, selected_key, *recent_keys, current_key), dim=1),
                torch.cat((static_value, selected_value, *recent_values, current_value), dim=1),
            )
            torch.testing.assert_close(output, expected, atol=2e-2, rtol=2e-2)
            recent_keys.append(current_key)
            recent_values.append(current_value)
    finally:
        backend.close_session(session)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA driver is unavailable")
@pytest.mark.parametrize("static_tokens", [0, 1])
def test_native_hard_budget_zero_selection_transitions(static_tokens):
    """Real selection/Copy/FA2: zero -> miss -> zero -> hit, including empty history."""
    torch.manual_seed(41)
    backend = AdaptiveIMIAttentionBackend(
        AdaptiveIMIConfig(
            min_sparse_context_length=0, retrieval_budget=0.4, cache_pages=8,
            static_prefix_tokens=static_tokens, static_suffix_tokens=static_tokens,
            partition="sequential_rope_pairs",
        ),
        kernels=_native_bundle(_IndexBuilder(sizes=(12, 6, 6))),
    )
    length = 24 + 2 * static_tokens
    request = RequestContext(batch_size=1, input_lengths=(length,), max_model_len=length + 4,
                             max_new_tokens=4, device="cuda:0")
    session = backend.create_session(_MODEL, request)
    try:
        key = torch.randn(1, length, 1, 128, device="cuda:0", dtype=torch.float16)
        value = torch.randn_like(key)
        prompt_query = torch.randn(1, length, 2, 128, device=key.device, dtype=key.dtype)
        # Cluster 0 alone exceeds the budget, so the warmup step selects nothing.
        prompt_query[0, -1, 0, 0] = 1
        backend.forward_prefill(prompt_query, key, value, layer_idx=0, session=session)
        backend.finalize_prefill(session)
        backend.prepare_decode(session)
        workspace = session.cache.cache_aware_workspace(0)
        static_positions = [0, length - 1] if static_tokens else []
        recent_keys, recent_values = [], []

        def cache_state():
            torch.cuda.synchronize()
            free = workspace.free_counts.item()
            queues = workspace.batch_promotion
            hot, cold = queues.counts[0].tolist()
            return dict(
                slots=workspace.slot_keys[0].tolist(),
                free=sorted(workspace.free_slots[0, :free].tolist()),
                hash={k: v for k, v in zip(workspace.hash_keys[0].tolist(),
                                           workspace.hash_values[0].tolist()) if k >= 0},
                hot=queues.hot[0, :hot].tolist(), cold=queues.cold[0, :cold].tolist(),
                pages=(workspace.hot_pages.item(), workspace.cold_pages.item()),
            )

        assert cache_state()["free"] == list(range(workspace.cache_pages))
        for step, sign in enumerate((1, -1, 1, -1)):
            before = cache_state()
            query = torch.randn(1, 1, 2, 128, device=key.device, dtype=key.dtype)
            query[0, 0, 0, 0] = sign
            current_key, current_value = torch.randn_like(key[:, :1]), torch.randn_like(value[:, :1])
            output = backend.forward_decode(query, current_key, current_value, layer_idx=0, session=session)
            selected_positions = list(range(static_tokens + 12, static_tokens + 18)) if sign < 0 else []
            positions = static_positions + selected_positions
            expected = _dense_reference(
                query,
                torch.cat([key[:, positions], *recent_keys, current_key], dim=1),
                torch.cat([value[:, positions], *recent_values, current_value], dim=1),
            )
            torch.testing.assert_close(output, expected, atol=2e-2, rtol=2e-2)
            assert workspace.valid_lengths.tolist() == [len(positions) + step]
            assert workspace.miss_counts.tolist() == [int(step == 1)]
            assert workspace.hit_counts.tolist() == [int(step == 3)]
            if sign > 0:
                assert workspace.promote_counts.tolist() == [0]
                assert cache_state() == before
            recent_keys.append(current_key)
            recent_values.append(current_value)
        torch.cuda.synchronize()
    finally:
        backend.close_session(session)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA driver is unavailable")
def test_prepare_warms_cache_with_last_prompt_query():
    """Prepare retrieves with the last prompt query and keeps its pages cached."""
    torch.manual_seed(23)
    backend = AdaptiveIMIAttentionBackend(
        AdaptiveIMIConfig(
            min_sparse_context_length=0, retrieval_budget=0.4, cache_pages=2,
            pages_per_cluster=1, static_prefix_tokens=1, static_suffix_tokens=1,
            partition="sequential_rope_pairs",
        ),
        kernels=_native_bundle(_IndexBuilder()),
    )
    request = RequestContext(batch_size=1, input_lengths=(26,), max_model_len=30,
                             max_new_tokens=4, device="cuda:0")
    session = backend.create_session(_MODEL, request)
    try:
        key = torch.randn(1, 26, 1, 128, device="cuda:0", dtype=torch.float16)
        value = torch.randn_like(key)
        prompt_query = torch.randn(1, 26, 2, 128, device=key.device, dtype=key.dtype)
        prompt_query[0, -1, 0, 0] = 1  # _SearchOps then ranks cluster 0 first.
        backend.forward_prefill(prompt_query, key, value, layer_idx=0, session=session)
        backend.finalize_prefill(session)
        backend.prepare_decode(session)
        workspace = session.cache.cache_aware_workspace(0)
        # Cluster 0's page is resident; the warmup token itself left no trace.
        assert workspace.free_counts.tolist() == [workspace.cache_pages - 1]
        assert int(workspace.prefix_length.item()) == int(workspace.static_length.item())
        assert workspace.recent_counts.tolist() == [0]
        assert workspace.base.recent_length == 0
        recent_keys, recent_values = [], []
        for step, (sign, misses, hits) in enumerate(((1, 0, 1), (-1, 1, 0))):
            query = torch.randn(1, 1, 2, 128, device=key.device, dtype=key.dtype)
            query[0, 0, 0, 0] = sign
            current_key, current_value = torch.randn_like(key[:, :1]), torch.randn_like(value[:, :1])
            output = backend.forward_decode(query, current_key, current_value, layer_idx=0, session=session)
            positions = [0, 25] + list(range(1, 9) if sign > 0 else range(9, 17))
            expected = _dense_reference(
                query,
                torch.cat([key[:, positions], *recent_keys, current_key], dim=1),
                torch.cat([value[:, positions], *recent_values, current_value], dim=1),
            )
            torch.testing.assert_close(output, expected, atol=2e-2, rtol=2e-2)
            assert workspace.valid_lengths.tolist() == [len(positions) + step]
            assert workspace.miss_counts.tolist() == [misses]
            assert workspace.hit_counts.tolist() == [hits]
            recent_keys.append(current_key)
            recent_values.append(current_value)
        torch.cuda.synchronize()
    finally:
        backend.close_session(session)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA driver is unavailable")
def test_decode_step_reports_stages_on_the_same_state():
    """The profiling entry is the decode body itself, with stage callbacks."""
    torch.manual_seed(29)
    backend = AdaptiveIMIAttentionBackend(
        AdaptiveIMIConfig(
            min_sparse_context_length=0, retrieval_budget=0.4, cache_pages=2,
            pages_per_cluster=1, static_prefix_tokens=1, static_suffix_tokens=1,
            partition="sequential_rope_pairs",
        ),
        kernels=_native_bundle(_IndexBuilder()),
    )
    request = RequestContext(batch_size=1, input_lengths=(26,), max_model_len=32,
                             max_new_tokens=6, device="cuda:0")
    session = backend.create_session(_MODEL, request)
    try:
        key = torch.randn(1, 26, 1, 128, device="cuda:0", dtype=torch.float16)
        value = torch.randn_like(key)
        backend.forward_prefill(torch.randn(1, 26, 2, 128, device=key.device, dtype=key.dtype),
                                key, value, layer_idx=0, session=session)
        backend.finalize_prefill(session)
        backend.prepare_decode(session)
        workspace = session.cache.cache_aware_workspace(0)
        recent_keys, recent_values = [], []
        for step in range(6):
            query = torch.randn(1, 1, 2, 128, device=key.device, dtype=key.dtype)
            query[0, 0, 0, 0] = 1 if step % 3 else -1
            current_key, current_value = torch.randn_like(key[:, :1]), torch.randn_like(value[:, :1])
            if step % 2:
                stages = []
                output = backend.decode_step(query, current_key, current_value, layer_idx=0,
                                             session=session, mark=stages.append)
                assert stages == ["start", "search", "plan", "gather",
                                  "attention", "promotion", "append_recent"]
            else:
                output = backend.forward_decode(query, current_key, current_value,
                                                layer_idx=0, session=session)
            positions = [0, 25] + list(range(1, 9) if step % 3 else range(9, 17))
            expected = _dense_reference(
                query,
                torch.cat([key[:, positions], *recent_keys, current_key], dim=1),
                torch.cat([value[:, positions], *recent_values, current_value], dim=1),
            )
            torch.testing.assert_close(output, expected, atol=2e-2, rtol=2e-2)
            assert workspace.recent_length == step + 1
            assert workspace.recent_counts.tolist() == [step + 1]
            recent_keys.append(current_key)
            recent_values.append(current_value)
    finally:
        backend.close_session(session)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA driver is unavailable")
def test_attention_failure_during_warmup_commits_nothing():
    class FailingAttention(_Attention):
        @staticmethod
        def decode(query, key, value, key_cache, value_cache, cache_seqlens):
            raise RuntimeError("attention failure")

    backend = AdaptiveIMIAttentionBackend(
        AdaptiveIMIConfig(
            min_sparse_context_length=0, retrieval_budget=0.4, cache_pages=2,
            pages_per_cluster=1, static_prefix_tokens=1, static_suffix_tokens=1,
            partition="sequential_rope_pairs",
        ),
        kernels=_native_bundle(_IndexBuilder(), FailingAttention()),
    )
    request = RequestContext(batch_size=1, input_lengths=(26,), max_model_len=30,
                             max_new_tokens=4, device="cuda:0")
    session = backend.create_session(_MODEL, request)
    try:
        key = torch.randn(1, 26, 1, 128, device="cuda:0", dtype=torch.float16)
        backend.forward_prefill(torch.randn(1, 26, 2, 128, device=key.device, dtype=key.dtype),
                                key, key + 1, layer_idx=0, session=session)
        backend.finalize_prefill(session)
        with pytest.raises(RuntimeError, match="attention failure"):
            backend.prepare_decode(session)
        torch.cuda.synchronize()
        workspace = session.cache.cache_aware_workspace(0)
        # Promotion and the recent append follow attention, so neither ran.
        assert workspace.free_counts.tolist() == [workspace.cache_pages]
        assert workspace.recent_counts.tolist() == [0]
        assert workspace.recent_length == 0
    finally:
        backend.close_session(session)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA unavailable')
def test_native_producers_overwrite_poisoned_step_state():
    backend=AdaptiveIMIAttentionBackend(AdaptiveIMIConfig(min_sparse_context_length=0,
        retrieval_budget=.4,cache_pages=8,static_prefix_tokens=1,static_suffix_tokens=1),
        kernels=_native_bundle(_IndexBuilder(sizes=(12,6,6))))
    session=backend.create_session(_MODEL,RequestContext(1,(26,),30,4,'cuda:0'))
    try:
        key=torch.randn(1,26,1,128,device='cuda',dtype=torch.float16)
        query=torch.randn(1,26,2,128,device='cuda',dtype=torch.float16)
        backend.forward_prefill(query,key,key,layer_idx=0,session=session)
        backend.finalize_prefill(session); backend.prepare_decode(session)
        w=session.cache.cache_aware_workspace(0)
        for sign in [1,-1,1,-1]:
            for name in ['valid_lengths','selected_clusters','miss_counts','miss_copy_counts',
                         'cluster_copy_counts','hit_counts','promote_counts','admit_starts']:
                getattr(w,name).fill_(123456789)
            w.similarity.fill_(float('nan'))
            q=torch.ones_like(query[:,:1]);q[0,0,0,0]=sign
            out=backend.forward_decode(q,key[:,:1],key[:,:1],layer_idx=0,session=session)
            assert torch.isfinite(out).all()
            assert w.miss_counts.item()+w.hit_counts.item()==int(sign<0)
            assert w.valid_lengths.item()==2+6*int(sign<0)+w.recent_length-1
    finally:
        backend.close_session(session)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("tokens,prepare", [(128, True), (129, True), (129, False)])
def test_generated_page_prefetch_lifetime(tokens, prepare):
    backend = AdaptiveIMIAttentionBackend(
        AdaptiveIMIConfig(min_sparse_context_length=0, retrieval_budget=.4, cache_pages=8,
                          static_prefix_tokens=1, static_suffix_tokens=1, generated_spill_chunk=64),
        kernels=_native_bundle(_IndexBuilder(sizes=(12, 6, 6))))
    session = backend.create_session(_MODEL, RequestContext(1, (26,), 26 + tokens, tokens, "cuda:0"))
    cache = session.cache
    try:
        key = torch.randn(1, 26, 1, 128, device="cuda", dtype=torch.float16)
        query = torch.randn(1, 26, 2, 128, device="cuda", dtype=torch.float16)
        backend.forward_prefill(query, key, key, layer_idx=0, session=session)
        backend.finalize_prefill(session)
        pending = cache._pending_pages.get(0)
        assert (pending is not None) == (tokens > 128)
        if prepare:
            backend.prepare_decode(session)
            assert not cache._pending_pages
            state = cache.cache_aware_workspace(0).generated_maintenance
            if pending is None:
                assert state is None
            else:
                keys, values = pending.result()
                assert state.page_keys is keys and state.page_values is values
                assert keys.is_pinned() and values.is_pinned()
    finally:
        backend.close_session(session)
    assert not cache._pending_pages
    assert cache._maint_executor is None
