"""Device page-cache sizing against an explicit memory budget."""
from dataclasses import dataclass, fields, is_dataclass

import torch


@dataclass(frozen=True)
class CachePlan:
    """One request's cache size and the numbers that produced it."""

    cache_pages: int
    budget_pages: int
    useful_pages: int
    free_bytes: int
    reserve_bytes: int
    fixed_bytes: int
    page_bytes: int
    resident_bytes: int = 0


def plan_cache_pages(*, free_bytes, reserve_bytes, fixed_bytes, page_bytes, useful_pages,
                     requested_pages=None, memory_limit_bytes=None):
    """Largest cache that fits the budget, capped at what the index can use.

    ``fixed_bytes`` is every other decode allocation still to be made and
    ``page_bytes`` the cost of one page across all layers. A smaller cache only
    lowers the hit rate, so shrinking is safe; an explicit request is honoured
    exactly or rejected before anything is allocated.
    """
    budget = free_bytes - reserve_bytes - fixed_bytes
    if memory_limit_bytes is not None:
        budget = min(budget, memory_limit_bytes)
    budget_pages = max(budget, 0) // page_bytes
    detail = (f"free={free_bytes}, reserve={reserve_bytes}, other decode buffers={fixed_bytes}, "
              f"bytes per page={page_bytes}")
    if requested_pages is not None:
        if requested_pages > budget_pages:
            raise MemoryError(f"cache_pages={requested_pages} exceeds the device budget of "
                              f"{budget_pages} pages ({detail})")
        pages = requested_pages
    else:
        pages = min(budget_pages, useful_pages)
        if pages < 1:
            raise MemoryError(f"no device memory left for the AdaptiveIMI page cache ({detail})")
    return CachePlan(pages, budget_pages, useful_pages, free_bytes, reserve_bytes, fixed_bytes, page_bytes)


def tensor_bytes(value):
    """Bytes held by the tensors of a (nested) workspace dataclass."""
    if isinstance(value, torch.Tensor):
        return value.numel() * value.element_size()
    if is_dataclass(value):
        return sum(tensor_bytes(getattr(value, field.name)) for field in fields(value))
    return 0


@dataclass(frozen=True)
class CacheDemand:
    fixed_bytes: int
    page_bytes: int
    useful_pages: int
    shared_savings: int
    retrieval_tokens: int
    prompt_tokens: int


def plan_joint_pages(demands, *, free_bytes, config):
    """Split one device budget by prompt geometry, independent of cluster occupancy."""
    if not demands:
        return []
    requested = config.cache_pages
    limit = config.cache_memory_bytes
    minimum = sum(d.page_bytes for d in demands)
    fixed = [d.fixed_bytes for d in demands]
    available = free_bytes - config.cache_reserve_bytes - sum(fixed)
    # page_bytes includes group count. Reserve one page per group before
    # splitting the remaining bytes in proportion to each group's token count.
    weight = sum(d.prompt_tokens * d.page_bytes for d in demands)

    def quota(d, budget):
        pages = 1 + (budget - minimum) * d.prompt_tokens // weight
        return pages if limit is None else min(pages, limit // d.page_bytes)

    required = minimum * (requested or 1)
    for i, d in enumerate(demands):
        pressure = (available < required if requested else
                    available < minimum or quota(d, available) * config.page_size < 2 * d.retrieval_tokens)
        if pressure and d.shared_savings > 0:
            fixed[i] -= d.shared_savings
    available = free_bytes - config.cache_reserve_bytes - sum(fixed)
    if available < required:
        raise MemoryError(f"joint cache budget insufficient: available={available}, minimum={required}")
    plans = []
    for d, f in zip(demands, fixed):
        # Never transfer unused pages from a shorter or less fragmented index
        # to another request: changing one document must not resize its peers.
        budget = requested or quota(d, available)
        plan = plan_cache_pages(free_bytes=budget*d.page_bytes, reserve_bytes=0, fixed_bytes=0,
                                page_bytes=d.page_bytes, useful_pages=d.useful_pages,
                                requested_pages=requested, memory_limit_bytes=limit)
        plans.append((CachePlan(plan.cache_pages, plan.budget_pages, d.useful_pages, free_bytes,
                                config.cache_reserve_bytes, f, d.page_bytes), f < d.fixed_bytes))
    return plans


def resident_fits(allocations, payloads):
    """A replica shares one driver free-memory reading across all requests."""
    plan = allocations[0][0]
    if any(shared for _, shared in allocations):
        return False
    # Round each large allocator segment up independently. Keep the full
    # paged fixed estimate as extra headroom for graph capture and scratch.
    unit = 2 << 20
    required = sum(p.fixed_bytes for p, _ in allocations)
    required += sum((size + unit - 1) // unit * unit for size in payloads)
    return required + plan.reserve_bytes <= plan.free_bytes
