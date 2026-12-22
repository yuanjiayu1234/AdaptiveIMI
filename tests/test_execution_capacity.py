"""Capacity bound independent of fragmented descriptor page storage."""
from itertools import product


def test_fragmented_pages_fit_hard_budget_bound():
    for sizes in product(range(1, 10), repeat=3):
        budget = sum(sizes)
        bound = (budget + 7 * min(3, budget)) // 8
        assert sum((s + 7) // 8 for s in sizes) <= bound
