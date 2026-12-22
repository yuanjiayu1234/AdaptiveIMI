"""Partition values, content keys, bounded lifetime and CUDA stream ordering."""
from copy import deepcopy

import pytest
import torch

from adaptive_imi.index.partition import build_sequential_rope_partition
from adaptive_imi.index.partition_cache import PartitionTensorCache, materialize_partition, partition_key


def reference(spec, batch, heads, dim):
    width = max(len(g) * 2 for h in spec['heads'].values() for g in h['groups'])
    ids = torch.zeros(batch * heads, 8, width, dtype=torch.int64)
    masks = torch.ones_like(ids, dtype=torch.bool)
    for b in range(batch):
        for h in range(heads):
            for i, group in enumerate(spec['heads'][str(h)]['groups']):
                dims = [d for p in group for d in (p, p + dim // 2)]
                ids[b * heads + h, i, :len(dims)] = torch.tensor(dims)
                masks[b * heads + h, i, :len(dims)] = False
    return ids, masks


@pytest.mark.parametrize('batch,heads,dim', [(1, 1, 16), (2, 3, 34), (1, 8, 128)])
def test_batched_partition_matches_old_algorithm(batch, heads, dim):
    spec = build_sequential_rope_partition(kv_heads=heads, head_dim=dim)
    spec['heads']['0']['groups'].reverse()
    actual = materialize_partition(partition_key(spec, batch, heads, dim, torch.device('cpu')))
    for a, b in zip(actual, reference(spec, batch, heads, dim)):
        assert a.is_contiguous()
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_cache_keys_use_content_and_geometry_and_obey_limits():
    spec = build_sequential_rope_partition(kv_heads=1, head_dim=16)
    cache = PartitionTensorCache(max_entries=2, max_bytes=4096)
    args = dict(batch_size=1, kv_heads=1, head_dim=16, device='cpu')
    first = cache.get(spec, **args)
    assert cache.get(deepcopy(spec), **args)[0].data_ptr() == first[0].data_ptr()
    spec['heads']['0']['groups'].reverse()
    changed = cache.get(spec, **args)
    assert changed[0].data_ptr() != first[0].data_ptr()
    assert not torch.equal(changed[0], first[0])
    cache.get(spec, **dict(args, batch_size=2))
    assert cache.stats()['entries'] == 2
    assert cache.stats()['hits'] == 1
    cache.clear()
    assert cache.stats()['tensor_bytes'] == 0
    # Eviction/clear must not invalidate existing consumers.
    torch.testing.assert_close(changed[0], reference(spec, 1, 1, 16)[0])
    small = PartitionTensorCache(max_bytes=1)
    small.get(spec, **args)
    assert small.stats()['entries'] == 0


def test_invalid_partition_is_rejected_before_caching():
    spec = build_sequential_rope_partition(kv_heads=1, head_dim=16)
    spec['heads']['0']['groups'][0] = [999]
    cache = PartitionTensorCache()
    with pytest.raises(ValueError, match='unique and in range'):
        cache.get(spec, batch_size=1, kv_heads=1, head_dim=16, device='cpu')
    assert cache.stats()['entries'] == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA driver is unavailable')
def test_partition_cache_cross_stream_and_eviction():
    cache = PartitionTensorCache(max_entries=1)
    spec = build_sequential_rope_partition(kv_heads=2, head_dim=34)
    args = dict(batch_size=2, kv_heads=2, head_dim=34, device='cuda:0')
    producer, consumer = torch.cuda.Stream(), torch.cuda.Stream()
    with torch.cuda.stream(producer):
        original = cache.get(spec, **args)
    with torch.cuda.stream(consumer):
        hit = cache.get(deepcopy(spec), **args)
        assert hit[0].data_ptr() == original[0].data_ptr()
        copied = tuple(t.clone() for t in hit)
        changed = deepcopy(spec)
        changed['heads']['0']['groups'].reverse()
        cache.get(changed, **args)
    del original, hit
    cache.clear()
    consumer.synchronize()
    for actual, expected in zip(copied, reference(spec, 2, 2, 34)):
        torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


def test_build_parameters_are_exact_keyed_readonly_constants():
    from unittest.mock import patch
    cache = PartitionTensorCache()
    args = dict(rows=3, tokens=17, k_values=(2, 1, 1, 1, 1, 1, 1, 1), device='cpu')
    first = cache.get_build_parameters(**args)
    assert first[0].tolist() == [17] * 3
    assert first[1].tolist() == [17] * 3
    assert first[2].tolist() == list(args['k_values'])
    # A hit must not allocate or transfer tensors at all.
    with patch('torch.tensor', side_effect=AssertionError('unexpected tensor creation')), \
            patch('torch.empty', side_effect=AssertionError('unexpected allocation')), \
            patch('torch.full', side_effect=AssertionError('unexpected allocation')):
        hit = cache.get_build_parameters(**args)
    assert all(a.data_ptr() == b.data_ptr() for a, b in zip(first, hit))
    changed_count = cache.get_build_parameters(**dict(args, tokens=19))
    changed_k = cache.get_build_parameters(**dict(args, k_values=(3,)*8))
    assert changed_count[1].tolist() == [19] * 3
    assert changed_k[2].tolist() == [3] * 8
    assert first[1].tolist() == [17] * 3
    assert cache.stats()['parameter_entries'] == 3
    cache.clear()
    assert cache.stats()['tensor_bytes'] == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA driver is unavailable')
def test_build_parameter_upload_cross_stream_and_eviction():
    cache = PartitionTensorCache(max_entries=1)
    args = dict(rows=8, tokens=16312, k_values=(3, 2, 2, 2, 2, 2, 2, 2), device='cuda:0')
    producer, consumer = torch.cuda.Stream(), torch.cuda.Stream()
    with torch.cuda.stream(producer):
        constants = cache.get_build_parameters(**args)
        assert constants[3].is_pinned()
    with torch.cuda.stream(consumer):
        counts_cpu, counts_gpu, k_gpu, _ = cache.get_build_parameters(**args)
        counts, ks = counts_gpu.clone(), k_gpu.clone()
        cache.get_build_parameters(**dict(args, tokens=100))
    del constants, counts_gpu, k_gpu
    cache.clear()
    consumer.synchronize()
    assert counts.cpu().tolist() == [16312] * 8
    assert ks.cpu().tolist() == list(args['k_values'])
