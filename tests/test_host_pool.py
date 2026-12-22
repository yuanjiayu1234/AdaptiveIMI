"""Pool accounting tests use pageable mocks; real DMA tests are CUDA-only."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from unittest.mock import patch

import pytest
import torch

from adaptive_imi.index.host_pool import PinnedOutputPool, RequestOutputLeases


@pytest.fixture
def mocked_pinned():
    empty, empty_like = torch.empty, torch.empty_like
    def allocate(*args, **kwargs):
        kwargs.pop("pin_memory", None)
        return empty(*args, **kwargs)
    def allocate_like(*args, **kwargs):
        kwargs.pop("pin_memory", None)
        return empty_like(*args, **kwargs)
    with patch("torch.empty", allocate), patch("torch.empty_like", allocate_like), \
            patch("torch.cuda.device", return_value=nullcontext()):
        yield


def test_pool_reuse_budget_and_double_release(mocked_pinned):
    pool = PinnedOutputPool(128)
    a, ak, _ = pool.acquire((1, 1, 8, 4), torch.float16, "cuda:0")
    assert pool.stats()["active_bytes"] == 128
    with pytest.raises(MemoryError):
        pool.acquire((1, 1, 8, 4), torch.float16, "cuda:0")
    pool.release(a)
    b, bk, _ = pool.acquire((1, 1, 8, 4), torch.float16, "cuda:0")
    assert bk.data_ptr() == ak.data_ptr()
    with pytest.raises(RuntimeError):
        pool.release(a)
    assert pool.clear() == 0  # Active memory cannot be cleared.
    pool.release(b)
    assert pool.clear() == 128
    assert pool.stats()["owned_bytes"] == 0


def test_pool_shape_dtype_and_allocation_failure(mocked_pinned):
    pool = PinnedOutputPool(128)
    a, _, _ = pool.acquire((1, 1, 8, 4), torch.float16, "cuda:0")
    pool.release(a)
    b, _, _ = pool.acquire((1, 1, 4, 4), torch.float32, "cuda:0")
    assert pool.stats()["evictions"] == 1
    pool.release(b)
    pool.clear()
    with patch("torch.empty_like", side_effect=RuntimeError("allocation failed")):
        with pytest.raises(RuntimeError, match="allocation failed"):
            pool.acquire((1, 1, 8, 4), torch.float16, "cuda:0")
    assert pool.stats()["owned_bytes"] == 0
    assert pool.stats()["active_leases"] == 0


def test_pool_sizes_itself_and_settles_at_the_largest_request(mocked_pinned):
    pool = PinnedOutputPool()
    small = [pool.acquire((1, 1, 8, 4), torch.float16, "cuda:0") for _ in range(2)]
    assert pool.stats()["limit_bytes"] is None and pool.stats()["owned_bytes"] == 256
    for lease, _, _ in small:
        pool.release(lease)
    # A larger request cannot use the idle blocks, so it replaces them.
    large, keys, values = pool.acquire((1, 1, 16, 4), torch.float16, "cuda:0")
    assert keys.shape == values.shape == (1, 1, 16, 4)
    assert pool.stats()["evictions"] == 2 and pool.stats()["owned_bytes"] == 256
    pool.release(large)
    # A smaller request is served from the larger block without allocating.
    again, small_keys, _ = pool.acquire((1, 1, 8, 4), torch.float16, "cuda:0")
    assert small_keys.shape == (1, 1, 8, 4) and small_keys.data_ptr() == keys.data_ptr()
    assert pool.stats()["allocations"] == 3 and pool.stats()["reuses"] == 1
    assert pool.stats()["active_bytes"] == 256
    pool.release(again)
    assert pool.clear() == 256

def test_pool_concurrent_requests_have_exclusive_storage(mocked_pinned):
    pool = PinnedOutputPool(128 * 8)
    with ThreadPoolExecutor(8) as executor:
        blocks = list(executor.map(lambda _: pool.acquire((1, 1, 8, 4), torch.float16, "cuda:0"), range(8)))
    assert len({keys.data_ptr() for _, keys, _ in blocks}) == 8
    assert pool.stats()["active_bytes"] == 128 * 8
    for lease, _, _ in blocks:
        pool.release(lease)


def test_request_failure_retains_lease_until_gpu_join(mocked_pinned):
    pool = PinnedOutputPool(128)
    request = RequestOutputLeases(pool, "cuda:0")
    request.allocate((1, 1, 8, 4), torch.float16, "cuda:0")
    with patch("torch.cuda.synchronize", side_effect=RuntimeError("GPU join failed")):
        with pytest.raises(RuntimeError, match="GPU join failed"):
            request.close()
    assert pool.stats()["active_leases"] == 1
    with patch("torch.cuda.synchronize") as sync:
        request.close()
        request.close()
        sync.assert_called_once_with("cuda:0")
    assert pool.stats()["active_bytes"] == 0
    with pytest.raises(RuntimeError, match="closed"):
        request.allocate((1, 1, 8, 4), torch.float16, "cuda:0")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA driver is unavailable")
def test_native_reorder_with_pooled_outputs_across_requests():
    from adaptive_imi.index.layout import PrefillLayout
    from adaptive_imi.index.native_builder import NativeGpuIMIIndexBuilder
    from adaptive_imi.index.partition import build_sequential_rope_partition
    from tests.fakes import build_native_layer

    pool = PinnedOutputPool(4096)
    builder = NativeGpuIMIIndexBuilder()
    from adaptive_imi.index.partition_cache import PartitionTensorCache
    partitions = PartitionTensorCache()
    pointers = []
    for shift in (0, 8):
        request = RequestOutputLeases(pool, "cuda:0")
        try:
            key = torch.randn(1, 66, 1, 16, device="cuda:0", dtype=torch.float16) + shift
            value = key + 1
            layout = PrefillLayout.from_kv(key, static_prefix_tokens=1, static_suffix_tokens=1, token_counts=[66])
            index = build_native_layer(
                builder, key=key, value=value, layout=layout,
                partition_spec=build_sequential_rope_partition(kv_heads=1, head_dim=16),
                explicit_k_values=(1,)*8, kmeans_iters=2, output_leases=request, partition_cache=partitions)
            ids = index.token_ids_by_cluster[0].cpu().long()
            assert index.list_keys.is_pinned() and index.list_keys.is_contiguous()
            torch.testing.assert_close(index.list_keys[0, 0], key[0, 1:65, 0].cpu()[ids], rtol=0, atol=0)
            torch.testing.assert_close(index.list_values[0, 0], value[0, 1:65, 0].cpu()[ids], rtol=0, atol=0)
            pointers.append(index.list_keys.data_ptr())
            del index
        finally:
            request.close()
    assert partitions.stats()["hits"] == 2
    partitions.clear()
    assert pointers[0] == pointers[1]
    assert pool.stats()["allocations"] == 1 and pool.stats()["reuses"] == 1
    pool.clear()


def test_failed_cache_build_returns_acquired_output(mocked_pinned):
    from adaptive_imi.cache.adaptive_imi import AdaptiveIMIKVCache
    from adaptive_imi.config.adaptive_imi import AdaptiveIMIConfig
    from adaptive_imi.index.partition_cache import PartitionTensorCache
    from adaptive_imi.index.lifecycle import PromptLayerPhase
    from tests.test_adaptive_prefill import AdaptivePrefillTests

    class FailingBuilder:
        def enqueue_layer(self, *, key, value, layout, config):
            config.output_leases.allocate((1, 1, 8, 4), torch.float16, "cuda:0")
            raise ValueError("injected reorder error")

    pool = PinnedOutputPool(128)
    cache = AdaptiveIMIKVCache(
        AdaptivePrefillTests.model_config,
        AdaptiveIMIConfig(static_prefix_tokens=1, static_suffix_tokens=1),
        batch_size=1, input_lengths=[8], max_model_len=16, max_new_tokens=2,
        device="cpu", index_builder=FailingBuilder(), host_pool=pool,
        partition_cache=PartitionTensorCache(),
    )
    # Inject only the mocked resource boundary; CPU KV validation stays enabled.
    cache._output_leases = RequestOutputLeases(pool, "cuda:0")
    key = torch.zeros(1, 8, 1, 16)
    cache.update_prefill(layer_idx=0, key=key, value=key, token_range=(0, 8))
    with pytest.raises(ValueError, match="injected reorder error"):
        cache.finish_prefill_layer(layer_idx=0)
    assert cache._prompt_layers[0].phase is PromptLayerPhase.FAILED
    assert len(cache._free_staging) == len(cache._staging)
    assert pool.stats()["active_leases"] == 1
    with patch("torch.cuda.synchronize"):
        cache.close()
    assert pool.stats()["active_leases"] == 0
