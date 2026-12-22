import random
import pytest
from tests.promotion_reference import plan_batch


def run(hot=(), cold=(), selected=(), pages=None, h=1, c=1, budget=10):
    return plan_batch(hot=hot, cold=cold, selected=selected,
                      pages=pages or {i: 1 for i in range(8)},
                      hot_capacity=h, cold_capacity=c, promotion_budget=budget)


def test_rank_and_miss_priority_match_approved_examples():
    result = run(hot=(0,), cold=(1,), selected=(1, 0))
    assert result.hot == (1,) and result.cold == (0,)
    result = run(hot=(0,), cold=(1,), selected=(1, 0, 2))
    assert result.hot == (1,) and result.cold == (2,)
    assert result.admissions == (2,) and result.victims == (0,)


def test_no_skipping_after_hot_prefix_exceeds_capacity():
    result = run(cold=(0, 1, 2), selected=(0, 1, 2), pages={0: 3, 1: 2, 2: 1}, h=4, c=6)
    assert result.hot == (0,) and result.hot_pages == 3
    assert result.cold == (1, 2)


def test_oversized_filter_and_budget_stop_are_distinct():
    result = run(selected=(0, 1, 2, 3), pages={0: 9, 1: 2, 2: 3, 3: 1}, c=4, budget=4)
    assert result.oversized_rejects == (0,)
    assert result.admissions == (1,)  # do not skip cluster 2 to fill with 3


def test_cold_capacity_filters_before_payload_copy():
    result = run(selected=(0, 1, 2), pages={0: 3, 1: 2, 2: 1}, c=4)
    assert result.admissions == (0,) and result.admitted_pages == 3


def test_zero_budget_still_promotes_hits():
    result = run(hot=(0,), cold=(1,), selected=(1, 2), budget=0)
    assert result.hot == (1,) and result.cold == (0,) and not result.admissions


def test_empty_access_preserves_queues_and_duplicate_rank_is_first():
    assert run(hot=(0,), cold=(1,)).cold == (1,)
    assert run(cold=(0, 1), selected=(1, 0, 1), c=2).hot == (1,)
    result = run(selected=(0,), h=0, c=0)
    assert not result.hot and not result.cold and result.oversized_rejects == (0,)


@pytest.mark.parametrize('kwargs', [dict(h=-1), dict(hot=(0,), cold=(0,)),
                                   dict(hot=(0, 1)), dict(selected=(9,))])
def test_invalid_state_is_rejected(kwargs):
    with pytest.raises(ValueError):
        run(**kwargs)


def test_deterministic_multistep_resource_invariants():
    rng = random.Random(42)
    pages = {i: rng.randint(1, 5) for i in range(30)}
    hot = cold = ()
    for _ in range(200):
        selected = [rng.randrange(30) for _ in range(12)]
        result = run(hot=hot, cold=cold, selected=selected, pages=pages, h=12, c=18, budget=9)
        resident = set(hot + cold)
        final = set(result.hot + result.cold)
        assert len(final) == len(result.hot) + len(result.cold)
        assert result.hot_pages <= 12 and result.cold_pages <= 18
        assert result.admitted_pages <= 9
        assert set(result.victims) == resident - final
        assert set(result.admissions) == final - resident
        assert set(result.admissions) <= set(selected)
        assert result.hot_pages == sum(pages[c] for c in result.hot)
        assert result.cold_pages == sum(pages[c] for c in result.cold)
        hot, cold = result.hot, result.cold
