"""CUB scan against the extension's thrust reference, and graph capture (rejects host synchronization).

The library always uses the CUB scan; the extension keeps the synchronous
thrust scan behind a trailing flag only as this test's reference.
"""
import pytest
import torch

from adaptive_imi.kernels.native import load_gather, load_index_builder
from adaptive_imi.index.partition import build_sequential_rope_partition
from adaptive_imi.index.partition_cache import materialize_partition, partition_key


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA driver is unavailable')
@pytest.mark.parametrize('batch,heads,tokens', [(1, 1, 1), (1, 2, 257), (2, 2, 513)])
def test_cub_scan_matches_thrust_across_rows_and_captures(batch, heads, tokens):
    module = load_index_builder()
    assert module.scan_backend == 'cub_workspace_v1'
    rows, dim = batch * heads, 16
    lengths = [max(1, tokens - row * 17) for row in range(rows)]
    # Integer-valued separated groups avoid stochastic reduction roundoff in the
    # kmeans preceding the scan, allowing exact metadata comparison.
    keys = torch.empty(batch, heads, tokens, dim, device='cuda:0', dtype=torch.float16)
    for row, length in enumerate(lengths):
        keys.view(rows, tokens, dim)[row].fill_(2)
        keys.view(rows, tokens, dim)[row, :length // 2].fill_(-2)
    counts = torch.tensor(lengths, device='cuda:0', dtype=torch.int32)
    ids, masks = materialize_partition(partition_key(
        build_sequential_rope_partition(kv_heads=heads, head_dim=dim), batch, heads, dim, torch.device('cuda:0')))
    ks = torch.tensor([2, 1, 1, 1, 1, 1, 1, 1], device='cuda:0', dtype=torch.int32)
    args = (keys, counts, ids, masks, ks, 2, 2, min(2, tokens))
    reference = module.run_hybrid_8way_kmeans(*args, True)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        warmup = module.run_hybrid_8way_kmeans(*args)
    stream.synchronize()
    del warmup
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph, stream=stream):
            actual = module.run_hybrid_8way_kmeans(*args)
        graph.replay()
        torch.cuda.synchronize()
        for row, length in enumerate(lengths):
            n = int(actual[3][row].item())
            assert n == int(reference[3][row].item())
            torch.testing.assert_close(actual[0][row, :length], reference[0][row, :length], rtol=0, atol=0)
            torch.testing.assert_close(actual[0][row, :length].sort().values,
                                       torch.arange(length, device='cuda:0', dtype=torch.int32))
            torch.testing.assert_close(actual[1][row, :n], reference[1][row, :n], rtol=0, atol=0)
            torch.testing.assert_close(actual[2][row, :n+1], reference[2][row, :n+1], rtol=0, atol=0)
            torch.testing.assert_close(actual[4][row, :n], reference[4][row, :n], rtol=0, atol=0)
            assert int(actual[1][row, :n].sum().item()) == length
            assert int(actual[2][row, n].item()) == length
    finally:
        torch.cuda.synchronize()
        graph.reset()
