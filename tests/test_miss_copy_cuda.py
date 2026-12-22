"""Check full KV bit patterns, including gaps and graph replay with changing counts."""
import pytest
import torch

from adaptive_imi.kernels.native import load_gather


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("capacity", [7, 257])
@pytest.mark.parametrize("entry", ["gather_copy_miss_chunks_profile", "gather_copy_selected_clusters_profile"])
def test_miss_copy(dtype, capacity, entry):
    copy = getattr(load_gather(), entry)
    counts = torch.tensor([0, 1, 15, 16, 17, 31, 32, 33, 63, 64, 65, capacity],
                          dtype=torch.int32, device="cuda").clamp_max_(capacity)
    groups = counts.numel()
    stride = capacity * 19 + 10
    shape = (groups, stride, 128)
    gen = torch.Generator().manual_seed(781)
    src = [torch.randint(-32768, 32768, shape, generator=gen, dtype=torch.int16,
                         pin_memory=True) for _ in range(2)]
    dst = [torch.empty(shape, dtype=torch.int16, device="cuda") for _ in src]
    col = torch.arange(capacity, dtype=torch.int32).repeat(groups, 1)
    offsets = (capacity - 1 - col) * 19
    sizes = col % 18 + 1
    sizes[:, 2::13] = 0
    starts = col * 19
    prefix = torch.tensor([5], dtype=torch.int32, device="cuda")
    args = (src[0].view(dtype), dst[0].view(dtype), src[1].view(dtype), dst[1].view(dtype),
            offsets.cuda(), sizes.cuda(), starts.cuda(), counts, groups, stride, stride, capacity, prefix)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        graph = torch.cuda.CUDAGraph()
        copy(*args)
        with torch.cuda.graph(graph, stream=stream):
            copy(*args)
        for replay in (False, True, True):
            counts.copy_(counts.roll(1))
            for buf in dst:
                buf.fill_(-123)
            if replay:
                graph.replay()
            else:
                copy(*args)
            for source, actual in zip(src, dst):
                expected = torch.full_like(source, -123)
                for row, count in enumerate(counts.tolist()):
                    for i in range(count):
                        a, b, length = int(offsets[row, i]), int(starts[row, i])+5, int(sizes[row, i])
                        expected[row, b:b+length] = source[row, a:a+length]
                assert torch.equal(actual.cpu(), expected)
