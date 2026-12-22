"""Hard-budget native selection boundaries."""

import pytest
import torch

from adaptive_imi.kernels.native import load_hard_budget


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("sizes,budget,expected", [
    ([6, 5, 1], 10, [0]),
    ([6, 4, 1], 10, [0, 1]),
    ([11, 1], 10, []),
    ([0, 6, 0, 4, 1], 10, [1, 3]),
    ([1, 2], 10, [0, 1]),
    ([1], 0, []),
    ([1] * 260, 256, list(range(256))),
    ([1] * 255 + [2, 1], 256, list(range(255))),
])
def test_native_hard_budget(sizes, budget, expected):
    padding = len(sizes)
    counts = torch.tensor([sizes + [0]] * 2, dtype=torch.int32, device="cuda")
    ids = torch.arange(padding + 1, device="cuda").repeat(2, 1)
    # Exercise output with a row stride larger than its logical width.
    storage = torch.full((2, padding + 4), -99, device="cuda", dtype=torch.int64)
    output = storage[:, :padding + 1]
    load_hard_budget().select_budget(ids, counts, budget, padding, output)
    reference = [i if i in expected else padding for i in range(padding + 1)]
    assert output.cpu().tolist() == [reference, reference]
    assert (storage[:, padding + 1:] == -99).all()


def test_native_adapter_uses_library_budget_and_reuses_output():
    from unittest.mock import patch
    from adaptive_imi.kernels.native_adaptive_imi_ops import NativeAdaptiveIMIOps

    class Budget:
        def select_budget(self, ids, sizes, budget, padding, output):
            assert budget == 10 and padding == 3
            lengths = sizes.gather(1, ids)
            output.copy_(torch.where((lengths > 0) & (lengths.cumsum(1) <= budget), ids, padding))
            return output

    with patch("torch.cuda.is_available", return_value=True), patch(
        "adaptive_imi.kernels.native.load_hard_budget", return_value=Budget()
    ) as loader:
        ops = NativeAdaptiveIMIOps(gpu_module=object(), copy_module=object())
        loader.assert_called_once_with()
    ids = torch.tensor([[0, 1, 2]])
    sizes = torch.tensor([[6, 5, 1, 0]], dtype=torch.int32)
    output = torch.empty_like(ids)
    result = ops.select_clusters(ids, sizes, token_budget=10, padding_cluster_id=3, output=output)
    assert result is output
    assert result.tolist() == [[0, 3, 3]]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_native_hard_budget_mixed_groups_and_repeated_calls():
    generator = torch.Generator().manual_seed(17)
    sizes = torch.randint(0, 20, (4, 602), generator=generator, dtype=torch.int32)
    sizes[:, -1] = 0
    ids = torch.stack([torch.randperm(602, generator=generator)[:550] for _ in range(4)])
    gpu_sizes, gpu_ids = sizes.cuda(), ids.cuda()
    output = torch.empty_like(gpu_ids)
    kernel = load_hard_budget()
    for budget in (500, 0, 10000, 17):
        expected = []
        for row in range(4):
            total = 0
            selected = []
            for idx in ids[row].tolist():
                size = int(sizes[row, idx])
                total += size
                selected.append(idx if size > 0 and total <= budget else 601)
            expected.append(selected)
        kernel.select_budget(gpu_ids, gpu_sizes, budget, 601, output)
        assert output.cpu().tolist() == expected
