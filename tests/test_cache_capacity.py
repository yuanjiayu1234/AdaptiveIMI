from dataclasses import dataclass

import pytest
import torch

from adaptive_imi import AdaptiveIMIConfig
from adaptive_imi.cache.capacity import plan_cache_pages, tensor_bytes

BASE = dict(reserve_bytes=100, fixed_bytes=200, page_bytes=10, useful_pages=1000)


def test_budget_limits_cache_and_index_size_caps_it():
    assert plan_cache_pages(free_bytes=800, **BASE).cache_pages == 50
    assert plan_cache_pages(free_bytes=10**6, **BASE).cache_pages == 1000
    assert plan_cache_pages(free_bytes=10**6, memory_limit_bytes=75, **BASE).cache_pages == 7


def test_explicit_request_is_exact_or_rejected_before_allocation():
    assert plan_cache_pages(free_bytes=800, requested_pages=50, **BASE).cache_pages == 50
    # An explicit request may exceed what the index can use; it is never silently changed.
    assert plan_cache_pages(free_bytes=10**6, requested_pages=2000, **BASE).cache_pages == 2000
    with pytest.raises(MemoryError, match="cache_pages=51 exceeds the device budget of 50 pages"):
        plan_cache_pages(free_bytes=800, requested_pages=51, **BASE)


@pytest.mark.parametrize("free_bytes", [0, 300, 309])
def test_no_room_for_a_single_page_is_reported(free_bytes):
    with pytest.raises(MemoryError, match="no device memory left"):
        plan_cache_pages(free_bytes=free_bytes, **BASE)


def test_tensor_bytes_counts_nested_workspace_tensors():
    @dataclass
    class Inner:
        a: torch.Tensor

    @dataclass
    class Outer:
        base: Inner
        b: torch.Tensor
        pages: int

    outer = Outer(Inner(torch.zeros(3, dtype=torch.int64)), torch.zeros((2, 2), dtype=torch.float16), 7)
    assert tensor_bytes(outer) == 24 + 8


@pytest.mark.parametrize("kwargs", [dict(cache_memory_bytes=0), dict(cache_memory_bytes=1.5),
                                    dict(cache_reserve_bytes=-1), dict(host_pool_bytes=0),
                                    dict(host_pool_bytes=1.5), dict(cache_hot_ratio=0.0),
                                    dict(cache_hot_ratio=1.0)])
def test_invalid_capacity_configuration(kwargs):
    with pytest.raises(ValueError):
        AdaptiveIMIConfig(**kwargs).validate()


def test_joint_cache_budget():
    from adaptive_imi.cache.capacity import CacheDemand, plan_joint_pages
    a = CacheDemand(100, 10, 10, 0, 2, 100)
    b = CacheDemand(200, 20, 30, 0, 2, 300)
    config = AdaptiveIMIConfig(cache_reserve_bytes=100)
    for free in (430, 450, 500, 802, 1099, 1100, 5000):
        plans = plan_joint_pages([a, b], free_bytes=free, config=config)
        assert sum(p.fixed_bytes + p.cache_pages * p.page_bytes for p, _ in plans) <= free - 100
        assert all(1 <= p.cache_pages <= p.useful_pages and not share for p, share in plans)
        assert plans == plan_joint_pages([b, a], free_bytes=free, config=config)[::-1]
        if free > 1100:
            assert [p.cache_pages for p, _ in plans] == [10, 30]
    with pytest.raises(MemoryError):
        plan_joint_pages([a, b], free_bytes=429, config=config)


def test_joint_cache_requested_and_shared():
    from adaptive_imi.cache.capacity import CacheDemand, plan_joint_pages
    ds = [CacheDemand(100, 10, 50, 40, 25, 100), CacheDemand(100, 10, 100, 30, 40, 200)]
    config = AdaptiveIMIConfig(cache_reserve_bytes=50, cache_pages=10)
    plans = plan_joint_pages(ds, free_bytes=380, config=config)
    assert all(shared and p.cache_pages == 10 for p, shared in plans)
    with pytest.raises(MemoryError):
        plan_joint_pages(ds, free_bytes=379, config=config)
    config = AdaptiveIMIConfig(cache_reserve_bytes=50, cache_memory_bytes=95)
    assert all(p.cache_pages == 9 for p, _ in plan_joint_pages(ds, free_bytes=5000, config=config))
    config = AdaptiveIMIConfig(cache_reserve_bytes=50, cache_memory_bytes=95, cache_pages=10)
    with pytest.raises(MemoryError):
        plan_joint_pages(ds, free_bytes=5000, config=config)

def test_joint_other_document_cannot_redistribute_pages():
    from dataclasses import replace
    from adaptive_imi.cache.capacity import CacheDemand, plan_joint_pages
    ds = [CacheDemand(100, 10, 150, 0, 3, 300), CacheDemand(100, 10, 100, 0, 3, 100)]
    config = AdaptiveIMIConfig(cache_reserve_bytes=0)
    a = plan_joint_pages(ds, free_bytes=1220, config=config)
    b = plan_joint_pages([ds[0], replace(ds[1], useful_pages=10)], free_bytes=1220, config=config)
    assert a[0] == b[0]
    assert [p.cache_pages for p, _ in a] == [76, 26]
    assert b[1][0].cache_pages == 10
