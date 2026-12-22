"""Tests for the first AdaptiveIMI prefill lifecycle."""

import unittest

import torch

from adaptive_imi.attention.adaptive_imi import (
    AdaptiveIMIAttentionBackend,
    AdaptiveIMISession,
)
from adaptive_imi.config.adaptive_imi import AdaptiveIMIConfig
from adaptive_imi.config.model import ModelConfig
from adaptive_imi.config.request import RequestContext
from adaptive_imi.index.metadata import LayerIndex
from adaptive_imi.kernels.bundle import KernelBundle
from adaptive_imi.kernels.capabilities import KernelCapabilities
from tests.fakes import FakeIndexTicket


class _FakeOps:
    capabilities = KernelCapabilities(name="fake", requires_cuda=False)


class _FakeAttention:
    capabilities = KernelCapabilities(name="fake-attention", requires_cuda=False)

    def __init__(self):
        self.calls = []

    def prefill(self, query, key, value, *, causal):
        self.calls.append((query, key, value, causal))
        return query

    def decode(self, *args, **kwargs):
        raise AssertionError("decode is not part of this prefill test")


class _FakeIndexBuilder:
    def __init__(self):
        self.calls = []

    def enqueue_layer(self, *, key, value, layout, config):
        self.calls.append((key, value, layout, config))
        return FakeIndexTicket(lambda: self.index(key, layout))

    def index(self, key, layout):
        batch, tokens, kv_heads, head_dim = key.shape
        middle = layout.middle_length
        rows = batch * kv_heads
        return LayerIndex(
            list_keys=torch.zeros((batch, kv_heads, middle, head_dim)),
            list_values=torch.zeros((batch, kv_heads, middle, head_dim)),
            centroids=torch.zeros((rows, 2, head_dim)),
            cluster_sizes=torch.tensor([[middle, 0]] * rows, dtype=torch.int32),
            cluster_offsets=torch.tensor([[0, middle, middle]] * rows, dtype=torch.int32),
            cluster_counts=torch.tensor([1] * rows, dtype=torch.int32),
            token_counts=torch.tensor([middle] * rows, dtype=torch.int32),
            token_ids_by_cluster=torch.arange(middle, dtype=torch.int32).repeat(rows, 1),
        )


class AdaptivePrefillTests(unittest.TestCase):
    model_config = ModelConfig(
        model_type="fake",
        num_layers=1,
        hidden_size=32,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        vocab_size=32,
    )
    request = RequestContext(
        batch_size=1,
        input_lengths=(8,),
        max_model_len=16,
        max_new_tokens=2,
        device="cpu",
    )

    def test_prefill_runs_flash_attention_and_publishes_layer_index(self):
        attention = _FakeAttention()
        builder = _FakeIndexBuilder()
        bundle = KernelBundle(
            model=_FakeOps(),
            attention=attention,
            sampling=_FakeOps(),
            adaptive_imi=_FakeOps(),
            index_builder=builder,
        )
        backend = AdaptiveIMIAttentionBackend(
            AdaptiveIMIConfig(min_sparse_context_length=0, 
                static_prefix_tokens=1,
                static_suffix_tokens=2,
                partition="sequential_rope_pairs",
            ),
            kernels=bundle,
        )
        session = backend.create_session(self.model_config, self.request)

        query = torch.zeros((1, 8, 2, 16))
        key = torch.arange(128, dtype=torch.float32).view(1, 8, 1, 16)
        value = key + 100
        output = backend.forward_prefill(
            query,
            key,
            value,
            layer_idx=0,
            session=session,
        )
        backend.finalize_prefill(session)

        self.assertIsInstance(session, AdaptiveIMISession)
        self.assertTrue(torch.equal(output, query))
        self.assertEqual(len(attention.calls), 1)
        self.assertEqual(len(builder.calls), 1)
        self.assertEqual(builder.calls[0][2].middle_length, 5)
        self.assertEqual(tuple(session.cache.static_kv(0)[0].shape), (1, 1, 3, 16))
        self.assertEqual(tuple(session.cache.layer_index(0).list_keys.shape), (1, 1, 5, 16))

    def test_prefill_requires_a_builder(self):
        backend = AdaptiveIMIAttentionBackend(
            AdaptiveIMIConfig(min_sparse_context_length=0, static_prefix_tokens=1, static_suffix_tokens=2),
            kernels=KernelBundle(
                model=_FakeOps(),
                attention=_FakeAttention(),
                sampling=_FakeOps(),
                adaptive_imi=_FakeOps(),
            ),
        )
        with self.assertRaisesRegex(RuntimeError, "GPU index builder"):
            backend.create_session(self.model_config, self.request)


if __name__ == "__main__":
    unittest.main()


def test_cache_owns_its_staging_slots_and_closes_them_after_prefill():
    from dataclasses import replace
    import pytest
    from adaptive_imi.cache.adaptive_imi import AdaptiveIMIKVCache
    from adaptive_imi.index.host_pool import PinnedOutputPool
    from adaptive_imi.index.partition_cache import PartitionTensorCache

    builder = _FakeIndexBuilder()
    model = replace(AdaptivePrefillTests.model_config, num_layers=2)
    config = AdaptiveIMIConfig(static_prefix_tokens=1, static_suffix_tokens=1)
    def make_cache():
        return AdaptiveIMIKVCache(
            model, config, batch_size=1, input_lengths=[8], max_model_len=16,
            max_new_tokens=2, device="cpu", index_builder=builder,
            host_pool=PinnedOutputPool(), partition_cache=PartitionTensorCache(),
        )
    first, second = make_cache(), make_cache()
    try:
        key = torch.zeros(1, 8, 1, 16)
        for cache in (first, second):
            for layer in range(2):
                cache.update_prefill(layer_idx=layer, key=key, value=key, token_range=(0, 8))
                cache.finish_prefill_layer(layer_idx=layer)
            cache.finalize_prefill()
        used = [id(call[3].staging) for call in builder.calls]
        owned = [{id(slot) for slot in cache._staging} for cache in (first, second)]
        assert set(used[:2]) <= owned[0] and set(used[2:]) <= owned[1]
        assert not owned[0] & owned[1]
        assert len(first._free_staging) == 2 and not first._inflight_staging
        with pytest.raises(RuntimeError, match="closed"):
            with builder.calls[0][3].staging.lease():
                pass
    finally:
        first.close()
        second.close()


def test_prefill_submits_index_before_attention_and_waits_at_layer_hook():
    from types import SimpleNamespace
    calls = []
    class Cache:
        def update_prefill(self, **kwargs):
            calls.append('kv_ready')
        def finish_prefill_layer(self, **kwargs):
            calls.append('index_submit')
        def after_prefill_layer(self):
            calls.append('backpressure')
    class Attention:
        def prefill(self, query, key, value, causal):
            calls.append('attention_submit')
            return query
    backend = AdaptiveIMIAttentionBackend(AdaptiveIMIConfig())
    session = AdaptiveIMISession(cache=Cache(), kernels=SimpleNamespace(attention=Attention()))
    query = torch.zeros(1, 1, 1, 16)
    backend.forward_prefill(query, query, query, layer_idx=0, session=session)
    calls.append('projection_mlp_submit')
    backend.after_prefill_layer(session)
    assert calls == ['kv_ready', 'index_submit', 'attention_submit', 'projection_mlp_submit', 'backpressure']
