"""Internal decode workspace for the static AdaptiveIMI path.

The public model-facing layout remains BTHD.  These structures isolate the
flat ``[batch * kv_heads, tokens, 1, head_dim]`` layout required by the
legacy-compatible CUDA gather and FlashAttention decode kernels.
"""

from dataclasses import dataclass

import torch


@dataclass
class StaticRetrievalPlan:
    """GPU-resident gather descriptors for one decode step."""

    selected_clusters: torch.Tensor
    source_offsets: torch.Tensor
    copy_sizes: torch.Tensor
    destination_offsets: torch.Tensor
    copy_counts: torch.Tensor


@dataclass
class DecodeWorkspace:
    """Per-layer buffers reused across synchronous static decode steps."""

    execution_keys: torch.Tensor
    execution_values: torch.Tensor
    valid_lengths: torch.Tensor
    similarity: torch.Tensor
    selected_clusters: torch.Tensor
    source_offsets: torch.Tensor
    copy_sizes: torch.Tensor
    destination_offsets: torch.Tensor
    copy_counts: torch.Tensor
    static_length: torch.Tensor
    # Device-side offset of the first dynamic retrieval slot: starts at
    # static_tokens and advances by 1 per generated token as recent KV is
    # written in-place directly into execution_keys/values.
    prefix_length: torch.Tensor
    # Device-side count of generated tokens per group; the kernels read and
    # advance it, so a captured graph needs no host value.
    recent_counts: torch.Tensor
    max_recent_tokens: int
    max_prefix_tokens: int
    retrieval_budget_tokens: int
    selection_scratch: torch.Tensor
    prompt_budgets: torch.Tensor
    probe_limits: torch.Tensor
    # Appends issued from Python, for the capacity check and diagnostics. A
    # captured graph replay appends on the device without passing through here.
    recent_length: int = 0
    # Only the sequential attention scratch may be shared between layers.
    # Spill/commit can overlap another layer, so it always uses this layer's KV.
    private_prefix: tuple[torch.Tensor, torch.Tensor] | None = None

    @property
    def prefix_kv(self):
        if self.private_prefix is not None:
            return self.private_prefix
        return self.execution_keys, self.execution_values

    def stage_prefix(self):
        if self.private_prefix is not None:
            keys, values = self.private_prefix
            self.execution_keys[:, :self.max_prefix_tokens].copy_(keys)
            self.execution_values[:, :self.max_prefix_tokens].copy_(values)

    @property
    def groups(self) -> int:
        return int(self.execution_keys.shape[0])

    @property
    def execution_stride(self) -> int:
        return int(self.execution_keys.shape[1])

    @property
    def nprobe(self) -> int:
        return int(self.selected_clusters.shape[1])

    def reset_step(self, *, producer_overwrites=False) -> None:
        """Clear step-local descriptors without reallocating CUDA buffers."""
        if producer_overwrites:
            return
        self.valid_lengths.zero_()
        self.similarity.zero_()
        self.selected_clusters.zero_()
        # Static-plan scratch is not consumed by the cache-aware decode path.

    def append_recent(self, key: torch.Tensor, value: torch.Tensor, adaptive_ops) -> None:
        """Append one generated BTHD token in-place into the execution prefix."""
        if key.shape != value.shape or key.ndim != 4 or int(key.shape[1]) != 1:
            raise ValueError("recent decode K/V must have matching shape [B, 1, KVH, D]")
        batch, _, kv_heads, head_dim = key.shape
        if int(batch) * int(kv_heads) != self.groups:
            raise ValueError("recent decode K/V batch/group shape mismatch")
        if int(head_dim) != int(self.execution_keys.shape[-1]):
            raise ValueError("recent decode K/V head_dim mismatch")
        if self.recent_length >= self.max_recent_tokens:
            raise RuntimeError("recent generated KV prefix is full")
        flat_key = key[:, 0].contiguous().reshape(self.groups, 1, 1, head_dim)
        flat_value = value[:, 0].contiguous().reshape(self.groups, 1, 1, head_dim)
        adaptive_ops.append_recent_inplace(
            flat_key,
            flat_value,
            *self.prefix_kv,
            self.prefix_length,
            self.recent_counts,
            self.max_prefix_tokens,
        )
        self.recent_length += 1


@dataclass
class ResidentWorkspace:
    """Packed prompt KV, without page lookup or promotion buffers."""

    base: DecodeWorkspace
    keys: torch.Tensor
    values: torch.Tensor
    generated_maintenance: object | None = None
    buffer_pages: int = 0
    cache_pages: int = 0

    def __getattr__(self, name):
        return getattr(self.base, name)

    def gather(self, adaptive, index, selected, mark):
        # Native hard-budget selection compacts positive-size clusters in
        # score order. The trailing padding column has size zero.
        w = self.base
        torch.gather(index.cluster_sizes, 1, selected, out=w.copy_sizes)
        torch.gather(index.cluster_offsets, 1, selected, out=w.source_offsets)
        ends = torch.cumsum(w.copy_sizes, 1, dtype=torch.int32)
        torch.sub(ends, w.copy_sizes, out=w.destination_offsets)
        torch.sum(w.copy_sizes > 0, 1, dtype=torch.int32, out=w.copy_counts)
        w.valid_lengths.copy_(ends[:, -1])
        mark("plan")
        adaptive.gather_miss(
            self.keys, w.execution_keys, self.values, w.execution_values,
            w.source_offsets, w.copy_sizes, w.destination_offsets, w.copy_counts,
            w.groups, self.keys.shape[2], w.execution_stride, w.nprobe, w.prefix_length,
        )


@dataclass
class CacheAwareWorkspace:
    """Native cache-aware descriptors and page metadata for one layer."""

    base: DecodeWorkspace
    cache_keys: torch.Tensor
    cache_values: torch.Tensor
    # Zero columns select direct addressing into hash_values. Otherwise
    # these parallel arrays hold the original open-addressed hash table.
    hash_keys: torch.Tensor
    hash_values: torch.Tensor
    slot_keys: torch.Tensor
    cluster_state: torch.Tensor
    hot_pages: torch.Tensor
    cold_pages: torch.Tensor
    free_slots: torch.Tensor
    free_counts: torch.Tensor
    miss_offsets: torch.Tensor
    miss_sizes: torch.Tensor
    miss_cumsum: torch.Tensor
    miss_cluster_cumsum: torch.Tensor
    miss_counts: torch.Tensor
    miss_copy_offsets: torch.Tensor
    miss_copy_sizes: torch.Tensor
    miss_copy_cumsum: torch.Tensor
    miss_copy_counts: torch.Tensor
    cluster_copy_offsets: torch.Tensor
    cluster_copy_sizes: torch.Tensor
    cluster_copy_cumsum: torch.Tensor
    cluster_copy_counts: torch.Tensor
    miss_page_keys: torch.Tensor
    admit_starts: torch.Tensor
    hit_offsets: torch.Tensor
    hit_sizes: torch.Tensor
    hit_cumsum: torch.Tensor
    hit_counts: torch.Tensor
    # Promotion descriptors are separate from retrieval descriptors because
    # promotion runs after attention has successfully consumed the execution
    # buffer.  They are allocated once and reused for every decode step.
    promote_src_offsets: torch.Tensor
    promote_dst_slots: torch.Tensor
    promote_sizes: torch.Tensor
    promote_counts: torch.Tensor
    page_size: int
    cache_pages: int
    buffer_pages: int
    hash_size: int
    # Attached by the backend during prepare_decode, after allocation.
    batch_promotion: object | None = None
    # Optional asynchronous generated-KV online maintenance state (enabled only
    # when max_new_tokens exceeds the active recent window).
    generated_maintenance: object | None = None

    def __getattr__(self, name: str):
        """Expose base execution buffers without duplicating workspace state."""
        base = self.__dict__.get("base")
        if base is not None and hasattr(base, name):
            return getattr(base, name)
        raise AttributeError(name)

    def reset_step(self, *, producer_overwrites=False) -> None:
        # Native similarity/selection/plan/admit write every value consumed in
        # this step. Descriptor tails are unreachable behind their counts.
        # Keep clearing for injected providers without that overwrite contract.
        if producer_overwrites:
            return
        self.base.reset_step()
        self.miss_counts.zero_()
        self.miss_copy_counts.zero_()
        self.cluster_copy_counts.zero_()
        self.hit_counts.zero_()
        self.promote_counts.zero_()
        self.admit_starts.fill_(-1)


def build_static_retrieval_plan(
    selected_clusters: torch.Tensor,
    cluster_offsets: torch.Tensor,
    cluster_sizes: torch.Tensor,
    *,
    padding_cluster_id: int,
    output: StaticRetrievalPlan | None = None,
) -> StaticRetrievalPlan:
    """Build contiguous cluster-copy descriptors using device tensor ops.

    This function performs no host-side per-row loop.  On CUDA, gather,
    cumsum, and masking stay on CUDA.  The actual KV movement is delegated to
    the injected native gather kernel.
    """
    if selected_clusters.ndim != 2:
        raise ValueError("selected_clusters must have shape [groups, nprobe]")
    if (
        cluster_offsets.ndim != 2
        or cluster_sizes.ndim != 2
        or int(cluster_offsets.shape[0]) != int(cluster_sizes.shape[0])
        or int(cluster_offsets.shape[1]) != int(cluster_sizes.shape[1]) + 1
    ):
        raise ValueError(
            "cluster offsets must have shape [groups, clusters + 1] and "
            "cluster sizes [groups, clusters]"
        )
    if selected_clusters.shape[0] != cluster_offsets.shape[0]:
        raise ValueError("selected cluster rows do not match index rows")
    safe = selected_clusters.to(dtype=torch.long).clamp(
        min=0,
        max=max(int(cluster_sizes.shape[1]) - 1, 0),
    )
    selected_sizes = torch.gather(cluster_sizes, 1, safe).to(dtype=torch.int32)
    valid = (selected_clusters != int(padding_cluster_id)) & (selected_sizes > 0)

    # The native gather kernel consumes only the first copy_counts[row]
    # descriptors. Stable sorting moves valid clusters to that prefix while
    # preserving top-k order. Empty clusters are treated exactly like padding.
    order = torch.argsort(valid.to(dtype=torch.int8), dim=1, descending=True, stable=True)
    compact_valid = valid.gather(1, order)
    compact_selected = selected_clusters.gather(1, order)
    compact_selected = torch.where(
        compact_valid,
        compact_selected,
        torch.full_like(compact_selected, int(padding_cluster_id)),
    )
    compact_safe = compact_selected.to(dtype=torch.long).clamp(
        min=0,
        max=max(int(cluster_sizes.shape[1]) - 1, 0),
    )
    source_offsets = torch.gather(cluster_offsets, 1, compact_safe).to(dtype=torch.int32)
    copy_sizes = torch.gather(cluster_sizes, 1, compact_safe).to(dtype=torch.int32)
    copy_sizes = torch.where(compact_valid, copy_sizes, torch.zeros_like(copy_sizes))
    destination_offsets = torch.cumsum(copy_sizes, dim=1, dtype=torch.int32) - copy_sizes
    copy_counts = compact_valid.sum(dim=1, dtype=torch.int32)
    if output is not None:
        output.selected_clusters.copy_(compact_selected)
        output.source_offsets.copy_(source_offsets)
        output.copy_sizes.copy_(copy_sizes)
        output.destination_offsets.copy_(destination_offsets)
        output.copy_counts.copy_(copy_counts)
        return output
    return StaticRetrievalPlan(
        selected_clusters=compact_selected,
        source_offsets=source_offsets,
        copy_sizes=copy_sizes,
        destination_offsets=destination_offsets,
        copy_counts=copy_counts,
    )
