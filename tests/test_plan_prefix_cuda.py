"""CUDA plan prefixes against a sequential oracle, including partial last pages."""
from itertools import accumulate

import pytest
import torch

from adaptive_imi.kernels.native import load_gather


def hash_position(key, capacity):
    mask = (1 << 64) - 1
    for factor in (0xff51afd7ed558ccd, 0xc4ceb9fe1a85ec53):
        key = ((key ^ (key >> 33)) * factor) & mask
    return (key ^ (key >> 33)) % capacity


def residents(sizes, group, capacity):
    keys, slots, mapping = [-1] * capacity, [-1] * capacity, {}
    for cluster, size in enumerate(sizes):
        for page in range((size + 7) // 8):
            # Three groups with no hits, all hits and interleaved hits.
            if group == 0 or (group == 2 and (cluster + page) % 2):
                continue
            key = (cluster << 32) | page
            pos = hash_position(key, capacity)
            while keys[pos] != -1:
                pos = (pos + 1) % capacity
            keys[pos], slots[pos] = key, len(mapping)
            mapping[key] = slots[pos]
    return keys, slots, mapping


def expected(selection, sizes, slots, capacity):
    hits, misses, tokens = [], [], 0
    for cluster in selection:
        pages = (sizes[cluster] + 7) // 8
        if len(hits) + len(misses) + pages > capacity:
            break
        tokens += sizes[cluster]
        for page in range(pages):
            key = (cluster << 32) | page
            size = min(8, sizes[cluster] - 8 * page)
            if key in slots:
                hits.append((slots[key], size, tokens - sizes[cluster] + 8 * page))
            else:
                misses.append((key, size, tokens - sizes[cluster] + 8 * page))
    return hits, misses, tokens


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("probes", [255, 256, 257, 513])
@pytest.mark.parametrize("capacity", [1, 22, 440, 1500])
def test_plan_prefix(probes, capacity):
    plan = load_gather().build_cache_aware_retrieval_plan
    groups, hash_size = 3, 4096
    sizes = [1, 7, 8, 9, 129, 519] + [1 + i % 13 for i in range(probes - 6)] + [0]
    tables = [residents(sizes, g, hash_size) for g in range(groups)]
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        def tensor(data, dtype=torch.int32):
            return torch.tensor(data, device="cuda", dtype=dtype)

        selected = torch.arange(probes, device="cuda").repeat(groups, 1)
        inputs = [selected, tensor([list(accumulate(sizes, initial=0))] * groups),
                  tensor([sizes] * groups), tensor([t[0] for t in tables], torch.int64),
                  tensor([t[1] for t in tables])]

        def buffer(width=capacity, dtype=torch.int32):
            return torch.empty((groups, width), dtype=dtype, device="cuda")

        miss_sizes, miss_prefix, miss_count = buffer(), buffer(), buffer(1)
        miss_keys = buffer(dtype=torch.int64)
        hit_slots, hit_sizes, hit_prefix, hit_count = buffer(), buffer(), buffer(), buffer(1)
        lengths = buffer(1)
        outputs = [buffer(), miss_sizes, miss_prefix, buffer(), miss_count,
                   buffer(), buffer(), buffer(), buffer(1),
                   buffer(probes), buffer(probes), buffer(probes), buffer(1),
                   miss_keys, buffer(probes), hit_slots, hit_sizes, hit_prefix, hit_count, lengths]
        args = inputs + outputs + [groups, probes, len(sizes), capacity, 8, hash_size, probes]
        plan(*args)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            plan(*args)
        for mode in ("ordered", "reverse_with_padding", "empty"):
            if mode == "reverse_with_padding":
                selected.copy_(selected.flip(1))
                selected[:, ::9] = probes
            if mode == "empty":
                selected.fill_(probes)
            for output in outputs:
                output.fill_(-9)
            graph.replay()
            for g, selection in enumerate(selected.tolist()):
                hits, misses, tokens = expected(selection, sizes, tables[g][2], capacity)
                assert lengths[g].item() == tokens
                assert hit_count[g].item() == len(hits)
                assert miss_count[g].item() == len(misses)
                for records, columns in [(hits, (hit_slots, hit_sizes, hit_prefix)),
                                         (misses, (miss_keys, miss_sizes, miss_prefix))]:
                    assert list(zip(*(c[g, :len(records)].tolist() for c in columns))) == records
            if probes == 257 and capacity == 1500:
                check_gather(load_gather(), sizes, tables, outputs, selected)


def check_gather(module, sizes, tables, outputs, selected):
    """Identical logical rows with cold, hot or mixed residency must match bitwise."""
    groups, capacity = outputs[0].shape
    prefix = 3
    n = sum(sizes)
    page_count = max(len(mapping) for _, _, mapping in tables)
    offsets = list(accumulate(sizes, initial=0))
    src = torch.arange(n, dtype=torch.float16)[None, :, None].expand(groups, n, 128)
    src = src.contiguous().pin_memory()
    values = (-src).pin_memory()
    cache = torch.zeros(groups, page_count, 8, 128, dtype=src.dtype)
    for g, (_, _, mapping) in enumerate(tables):
        for key, slot in mapping.items():
            start = offsets[key >> 32] + (key & 0xffffffff) * 8
            length = min(8, offsets[(key >> 32) + 1] - start)
            cache[g, slot, :length] = src[g, start:start + length]
    cache = cache.cuda()
    dest = torch.full((groups, n + prefix, 128), -1., device='cuda', dtype=src.dtype)
    other = dest.clone()
    static = torch.tensor(prefix, dtype=torch.int32, device='cuda')
    module.gather_copy_miss_chunks_profile(src, dest, values, other, *outputs[5:9],
                                         groups, n, n + prefix, capacity, static)
    module.gather_copy_hit_chunks_profile(cache, dest, -cache, other, outputs[1],
                                         outputs[2], outputs[4], *outputs[15:19],
                                         groups, page_count, n + prefix, capacity, static)
    for g, order in enumerate(selected.tolist()):
        length = int(outputs[-1][g])
        expected = torch.cat([src[g, offsets[c]:offsets[c + 1]] for c in order])[:length]
        for buf, ref in [(dest, expected), (other, -expected)]:
            row = buf[g].cpu()
            assert (row[:prefix] == -1).all()
            assert torch.equal(row[prefix:prefix + length], ref)
            assert (row[prefix + length:] == -1).all()
