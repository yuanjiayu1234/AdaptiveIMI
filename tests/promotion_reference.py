"""Test-only batch hot/cold policy oracle; never imported by inference code."""
from dataclasses import dataclass


@dataclass(frozen=True)
class BatchPromotionResult:
    hot: tuple[int, ...]
    cold: tuple[int, ...]
    admissions: tuple[int, ...]
    victims: tuple[int, ...]
    oversized_rejects: tuple[int, ...]
    hot_pages: int
    cold_pages: int
    admitted_pages: int


def plan_batch(*, hot, cold, selected, pages, hot_capacity, cold_capacity, promotion_budget):
    """All sequences are priority ordered; selected position defines rank.

    pages maps valid nonempty cluster IDs to page counts. Padding is removed
    before entering the policy. Duplicate selected IDs keep their first rank.
    Victims are returned in old hot+cold order, without prescribing slot order.
    """
    if min(hot_capacity, cold_capacity, promotion_budget) < 0:
        raise ValueError("capacities and promotion budget must be nonnegative")
    hot, cold, selected = tuple(hot), tuple(cold), tuple(dict.fromkeys(selected))
    old = hot + cold
    if len(set(old)) != len(old):
        raise ValueError("resident queues must be disjoint and unique")
    for cluster in (*old, *selected):
        if cluster not in pages or pages[cluster] <= 0:
            raise ValueError("cluster must have a positive page count")
    if sum(pages[c] for c in hot) > hot_capacity or sum(pages[c] for c in cold) > cold_capacity:
        raise ValueError("initial queues exceed capacity")

    def prefix(sequence, capacity):
        used, count = 0, 0
        for cluster in sequence:
            if used + pages[cluster] > capacity:
                break
            used += pages[cluster]
            count += 1
        return tuple(sequence[:count]), tuple(sequence[count:]), used

    resident = set(old)
    hits = tuple(c for c in selected if c in resident)
    touched = set(hits)
    hot_candidates = hits + tuple(c for c in hot if c not in touched)
    new_hot, demoted, hot_pages = prefix(hot_candidates, hot_capacity)
    cold_candidates = demoted + tuple(c for c in cold if c not in touched)
    misses = tuple(c for c in selected if c not in resident)
    oversized = tuple(c for c in misses if pages[c] > cold_capacity)
    eligible = tuple(c for c in misses if pages[c] <= cold_capacity)
    candidates, _, _ = prefix(eligible, promotion_budget)
    new_cold, _, cold_pages = prefix(candidates + cold_candidates, cold_capacity)
    admitted = tuple(c for c in new_cold if c not in resident)
    retained = set(new_hot + new_cold)
    return BatchPromotionResult(new_hot, new_cold, admitted,
                                tuple(c for c in old if c not in retained), oversized,
                                hot_pages, cold_pages, sum(pages[c] for c in admitted))
