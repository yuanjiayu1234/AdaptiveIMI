"""Exercise the native delta gather in eager mode and in a captured graph."""
import importlib.util
import os
from pathlib import Path

import pytest
import torch

from adaptive_imi.kernels.native import load_gather

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def reference(selected, tails, prev, sizes, keys, values, dst, val, lengths, flags, limit, budget):
    for row, probes in enumerate(selected.tolist()):
        pos = int(lengths[row])
        end = min(pos + budget, dst.shape[1])
        flag = 0
        for c in probes:
            if not 0 <= c < tails.shape[1]:
                continue
            page = int(tails[row, c])
            for _ in range(limit):
                if page < 0:
                    break
                if page >= sizes.shape[1]:
                    flag = 4
                    break
                n = int(sizes[row, page])
                take = min(n, end - pos)
                flag = max(flag, int(take < n))
                dst[row, pos:pos+take] = keys[row, page, :take]
                val[row, pos:pos+take] = values[row, page, :take]
                pos += take
                page = int(prev[row, page])
            if 0 <= page < sizes.shape[1]:
                flag = max(flag, 2)
        lengths[row] = pos
        flags[row] = flag


def kernels():
    yield load_gather().gather_selected_cluster_delta_pages
    if path := os.getenv("DELTA_BASELINE_SO"):
        spec = importlib.util.spec_from_file_location(Path(path).name.split(".")[0], path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        yield module.gather_selected_cluster_delta_pages


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("n,budget,limit", [
    (1, 0, 2), (31, 5, 1), (255, 51, 2), (256, 128, 3),
    (257, 204, 2), (1025, 2048, 3), (8193, 77, 2)])
def test_delta(dtype, n, budget, limit):
    gen = torch.Generator().manual_seed(900+n)
    rows, pages, dim = 5, 96, 128
    ids = torch.randint(-1, 35, (rows, n), generator=gen)
    ids[:, -1] = 1
    tails = torch.full((rows, 33), -1, dtype=torch.int32)
    tails[1:, :32] = torch.arange(2, pages, 3, dtype=torch.int32)
    tails[3, 1] = pages
    tails[4, :] = -1
    tails[4, 1] = 0
    ids[4, :-1] = -1
    prev = torch.arange(-1, pages-1, dtype=torch.int32).repeat(rows, 1)
    prev[:, ::3] = -1
    sizes = torch.randint(0, 9, (rows, pages), generator=gen, dtype=torch.int32)
    sizes[:, 0] = 8
    kv = torch.randn((2, rows, pages, 8, dim), generator=gen, dtype=dtype).pin_memory()
    dst = torch.full((rows, budget+13, dim), -9, dtype=dtype)
    lengths = torch.tensor([0, 4, budget+11, 2, 5], dtype=torch.int32)
    flags = torch.full((rows,), -1, dtype=torch.int32)
    initial = [dst, -dst, lengths, flags]
    expected = [x.clone() for x in initial]
    reference(ids, tails, prev, sizes, *kv, *expected, limit, budget)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        for kernel in kernels():
            meta = [x.cuda() for x in (ids, tails, prev, sizes)]
            out = [x.cuda() for x in initial]
            args = (*meta, *kv, *out, limit, budget)
            kernel(*args)
            for x, y in zip(out, expected):
                assert torch.equal(x.cpu(), y)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                kernel(*args)
            for empty in (True, False):
                for x, y in zip(out, initial):
                    x.copy_(y)
                if empty:
                    meta[1].fill_(-1)
                else:
                    meta[1].copy_(tails)
                graph.replay()
                for x, y in zip(out, [*initial[:3], torch.zeros_like(flags)] if empty else expected):
                    assert torch.equal(x.cpu(), y)
