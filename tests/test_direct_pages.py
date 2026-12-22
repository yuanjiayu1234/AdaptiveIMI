from types import SimpleNamespace

import pytest
import torch

from adaptive_imi.cache.adaptive_imi import _direct_table_fits


def index(sizes, offsets):
    return SimpleNamespace(cluster_sizes=torch.tensor(sizes, dtype=torch.int32),
                           cluster_offsets=torch.tensor(offsets, dtype=torch.int32))


def test_direct_capacity_includes_tail_and_worst_group():
    layout = index([[1, 7, 0], [7, 9, 0]], [[0, 1, 8, 8], [0, 7, 16, 16]])
    assert _direct_table_fits(layout, 8, 3)
    assert not _direct_table_fits(layout, 8, 2)
    assert not _direct_table_fits(layout, 4, 3)
    assert not _direct_table_fits(layout, 8, 0)


@pytest.mark.parametrize("offsets", [[-1, 9, 10], [0, 8, 10], [0, 9, 8], [0, 9]])
def test_direct_rejects_invalid_offsets(offsets):
    assert not _direct_table_fits(index([[9, 1]], [offsets]), 8, 16)


def test_direct_address_disjoint_for_all_alignments():
    for start in range(8):
        for size in (1, 7, 8, 9, 128, 129, 519):
            end = start + size
            layout = index([[size, 1]], [[start, end, end + 1]])
            second = 1 + end // 8
            assert _direct_table_fits(layout, 8, second + 1)
            assert not _direct_table_fits(layout, 8, second)
            assert start // 8 + (size - 1) // 8 < second
