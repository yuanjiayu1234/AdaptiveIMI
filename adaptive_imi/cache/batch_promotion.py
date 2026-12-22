"""Batch-LRU promotion workspace; owns the hot/cold queue state."""
from dataclasses import dataclass
from contextlib import nullcontext

import torch

from ..kernels.native import load_batch_promotion


@dataclass
class BatchPromotionState:
    hot: torch.Tensor
    cold: torch.Tensor
    counts: torch.Tensor
    ranks: torch.Tensor
    scratch: torch.Tensor
    hot_capacity: int
    # Set by profiling tools around an uncaptured step to label promotion stages.
    trace_enabled: bool = False

    @classmethod
    def create(cls, workspace, index, hot_ratio):
        load_batch_promotion()  # Compile/load during preparation, never decode.
        g, cap, probes = workspace.groups, workspace.cache_pages, workspace.nprobe
        options = dict(dtype=torch.int32, device=index.cluster_sizes.device)
        # Both queues keep at least one page whenever the cache has two.
        hot_capacity = max(1, min(int(cap * hot_ratio), cap - 1))
        return cls(torch.full((g, cap), -1, **options), torch.full((g, cap), -1, **options),
                   torch.zeros((g, 2), **options), torch.empty_like(index.cluster_sizes),
                   torch.empty((g, 3 * probes + 3 * cap), **options), hot_capacity)

    def _range(self, name):
        return torch.profiler.record_function(name) if self.trace_enabled else nullcontext()

    def promote(self, workspace, index, selected, prefix_length):
        w = workspace
        if not isinstance(prefix_length, torch.Tensor):
            prefix_length = torch.tensor(int(prefix_length), dtype=torch.int32, device=selected.device)
        with self._range("batch/arguments"):
            tensors = [selected, index.cluster_sizes, self.hot, self.cold, self.counts,
                       w.cluster_state, self.ranks, self.scratch, w.slot_keys, w.free_slots,
                       w.miss_page_keys, w.miss_cumsum, w.miss_sizes, w.miss_counts,
                       w.promote_src_offsets, w.promote_dst_slots, w.promote_sizes, w.promote_counts,
                       w.execution_keys, w.execution_values, w.cache_keys, w.cache_values,
                       w.free_counts, w.hot_pages, w.cold_pages]
            if w.hash_keys.size(1) == 0:
                tensors.append(index.cluster_offsets)
            hot_capacity = self.hot_capacity
        with self._range("batch/lifetime"):
            selected.record_stream(torch.cuda.current_stream(selected.device))
        with self._range("batch/native_call"):
            load_batch_promotion().promote(tensors, hot_capacity, w.cache_pages-hot_capacity,
                                          w.buffer_pages, prefix_length, w.hash_keys,
                                          w.hash_values, self.trace_enabled)
