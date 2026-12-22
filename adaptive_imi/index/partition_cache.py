"""Bounded read-only partition and build constants owned by an attention backend."""
from collections import OrderedDict
from threading import Lock

import torch

from .partition import validate_partition_spec


def partition_key(spec, batch_size, kv_heads, head_dim, device):
    if batch_size <= 0 or kv_heads <= 0:
        raise ValueError("partition batch size and KV heads must be positive")
    validate_partition_spec(spec, kv_heads=kv_heads, head_dim=head_dim)
    groups = tuple(tuple(tuple(int(p) for p in group) for group in spec["heads"][str(h)]["groups"])
                   for h in range(kv_heads))
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    return groups, batch_size, kv_heads, head_dim, device


def materialize_partition(key):
    groups, batch_size, _, head_dim, device = key
    width = max(2 * len(group) for head in groups for group in head)
    ids, masks = [], []
    for head in groups:
        head_ids, head_masks = [], []
        for group in head:
            dims = [dim for pair in group for dim in (pair, pair + head_dim // 2)]
            head_ids.append(dims + [0] * (width - len(dims)))
            head_masks.append([False] * len(dims) + [True] * (width - len(dims)))
        ids.append(head_ids)
        masks.append(head_masks)
    # Build two complete contiguous CPU tensors, then transfer each once.
    ids = torch.tensor(ids * batch_size, dtype=torch.int64)
    masks = torch.tensor(masks * batch_size, dtype=torch.bool)
    return ids.to(device), masks.to(device)


def materialize_build_parameters(key):
    _, rows, tokens, k_values, device = key
    cpu_counts = torch.full((rows,), tokens, dtype=torch.int32)
    gpu_counts = torch.full((rows,), tokens, dtype=torch.int32, device=device)
    cpu_k = torch.empty((8,), dtype=torch.int32, pin_memory=device.type == "cuda")
    cpu_k.copy_(torch.tensor(k_values, dtype=torch.int32))
    gpu_k = torch.empty((8,), dtype=torch.int32, device=device)
    gpu_k.copy_(cpu_k, non_blocking=device.type == "cuda")
    # Retain the pinned upload source in the bounded entry and pending task.
    return cpu_counts, gpu_counts, gpu_k, cpu_k


class PartitionTensorCache:
    def __init__(self, max_entries=64, max_bytes=16 * 1024**2):
        if max_entries <= 0 or max_bytes <= 0:
            raise ValueError("partition cache limits must be positive")
        self.max_entries, self.max_bytes = max_entries, max_bytes
        self._entries = OrderedDict()
        self._bytes = self._hits = self._misses = 0
        self._lock = Lock()

    def get(self, spec, *, batch_size, kv_heads, head_dim, device):
        key = partition_key(spec, batch_size, kv_heads, head_dim, device)
        return self._lookup(key, materialize_partition)

    def get_build_parameters(self, *, rows, tokens, k_values, device):
        k_values = tuple(int(value) for value in k_values)
        if rows <= 0 or tokens <= 0 or len(k_values) != 8 or any(k <= 0 for k in k_values):
            raise ValueError("invalid build parameter geometry or K values")
        device = torch.device(device)
        if device.type == "cuda" and device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        return self._lookup(("build_parameters", rows, tokens, k_values, device), materialize_build_parameters)

    def _lookup(self, key, create):
        with self._lock:
            if key in self._entries:
                tensors, ready, size = self._entries.pop(key)
                self._entries[key] = (tensors, ready, size)
                self._hits += 1
            else:
                self._misses += 1
                tensors = create(key)
                ready = None
                if key[-1].type == "cuda":
                    ready = torch.cuda.Event()
                    ready.record(torch.cuda.current_stream(key[-1]))
                size = sum(t.numel() * t.element_size() for t in tensors)
                if size <= self.max_bytes:
                    while self._entries and (len(self._entries) >= self.max_entries or self._bytes + size > self.max_bytes):
                        _, (_, _, removed) = self._entries.popitem(last=False)
                        self._bytes -= removed
                    self._entries[key] = (tensors, ready, size)
                    self._bytes += size
            if ready is not None:
                stream = torch.cuda.current_stream(key[-1])
                stream.wait_event(ready)
                for tensor in tensors:
                    if tensor.is_cuda:
                        tensor.record_stream(stream)
            return tensors

    def clear(self):
        with self._lock:
            self._entries.clear()
            self._bytes = 0

    def stats(self):
        with self._lock:
            gpu_bytes = sum(t.numel() * t.element_size() for tensors, _, _ in self._entries.values()
                            for t in tensors if t.is_cuda)
            return dict(entries=len(self._entries), tensor_bytes=self._bytes,
                        gpu_tensor_bytes=gpu_bytes, host_tensor_bytes=self._bytes-gpu_bytes,
                        parameter_entries=sum(key[0] == "build_parameters" for key in self._entries),
                        hits=self._hits, misses=self._misses)
