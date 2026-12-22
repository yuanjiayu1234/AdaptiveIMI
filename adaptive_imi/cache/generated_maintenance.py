"""Asynchronous chunked generated-KV routing, packing, and commit state.

Follows AdaptiveIMI section 7.4.3 while keeping single-request TPOT minimal:
- Short generations (max_new_tokens <= 2 * spill_chunk) do not allocate this
  state at all and pay zero extra kernel or memory overhead.
- Long generations keep an active in-place recent window of 2 * spill_chunk
  tokens in each layer’s persistent prefix. Every spill_chunk steps, the
  oldest chunk is routed on an independent CUDA maintenance stream and packed
  into immutable pinned CPU delta pages on a background worker thread.
- Once packing completes, a single commit on the decode stream publishes the
  delta-page linked list, applies the incremental centroid/count update, and
  compacts the remaining active recent tail in-place without invalidating the
  captured decode CUDA Graph.
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import Any

import torch


# Cap per-step delta-page retrieval tokens so shared memory in
# gather_selected_cluster_delta_pages_kernel (8 bytes/token plus scan scratch)
# stays well within the 48 KiB default per-block limit on every CUDA device.
MAX_DELTA_RETRIEVAL_BUDGET = 2048


def compute_delta_budget(
    *,
    max_new_tokens: int,
    retrieval_budget: float,
    page_size: int,
) -> int:
    """Compute a safe per-step token budget for committed generated delta pages."""
    raw = max(int(page_size), int(int(max_new_tokens) * float(retrieval_budget)))
    return min(raw, MAX_DELTA_RETRIEVAL_BUDGET)


def compute_delta_total_pages(
    *,
    max_new_tokens: int,
    n_clusters: int,
    page_size: int,
) -> int:
    """Maximum occupied pages per group, including partially filled tails.

    Each first page costs one token. Every additional page for a cluster
    requires another page_size tokens because the packer reuses its tail
    across spills. Page IDs start at zero and -1 is the empty sentinel.
    """
    tokens = int(max_new_tokens)
    first = min(tokens, int(n_clusters))
    return max(1, first + (tokens - first) // int(page_size))


@dataclass
class GeneratedMaintenanceState:
    """Per-layer asynchronous spill/route/pack/commit state for generated KV."""

    spill_chunk: int
    static_tokens: int
    page_size: int
    delta_pages_per_cluster: int
    delta_budget: int
    # Device live delta-page metadata read inside the captured decode graph.
    dev_cluster_tails: torch.Tensor
    dev_page_prev: torch.Tensor
    dev_page_sizes: torch.Tensor
    dev_overflow_flags: torch.Tensor
    dev_effective_counts: torch.Tensor
    dev_centroid_mask: torch.Tensor
    # Device staging for the single in-flight spill chunk.
    dev_staging_keys: torch.Tensor
    dev_staging_values: torch.Tensor
    dev_assignments: torch.Tensor
    dev_out_cluster_ids: torch.Tensor
    dev_out_cluster_tails: torch.Tensor
    dev_out_page_ids: torch.Tensor
    dev_out_page_prev: torch.Tensor
    dev_out_page_sizes: torch.Tensor
    # Scratch buffer for non-overlapping in-place compaction of the recent tail.
    dev_compact_keys: torch.Tensor
    dev_compact_values: torch.Tensor
    # Pinned CPU delta-page pool and packer metadata (UVA-readable by GPU).
    page_keys: torch.Tensor
    page_values: torch.Tensor
    host_assignments: torch.Tensor
    host_staging_keys: torch.Tensor
    host_staging_values: torch.Tensor
    host_cluster_heads: torch.Tensor
    host_cluster_tails: torch.Tensor
    host_page_prev: torch.Tensor
    host_page_sizes: torch.Tensor
    host_next_pages: torch.Tensor
    host_out_cluster_ids: torch.Tensor
    host_out_cluster_heads: torch.Tensor
    host_out_cluster_tails: torch.Tensor
    host_out_page_ids: torch.Tensor
    host_out_page_prev: torch.Tensor
    host_out_page_sizes: torch.Tensor
    # Shared async execution resources (owned by AdaptiveIMIKVCache).
    maint_stream: Any
    executor: ThreadPoolExecutor
    # Host-side state machine advanced once per executed decode step.
    fixed_commit: bool = False
    unspilled_tokens: int = 0
    _in_flight: Future | None = field(default=None, repr=False)
    _committed_chunks: int = 0
    _spilled_chunks: int = 0

    @staticmethod
    def allocate_page_pair(device, dtype, groups, n_clusters, max_new_tokens, page_size, head_dim):
        pages = compute_delta_total_pages(
            max_new_tokens=max_new_tokens, n_clusters=n_clusters, page_size=page_size)
        shape = (groups, pages, page_size, head_dim)
        with torch.cuda.device(device), torch.inference_mode():
            return (torch.empty(shape, dtype=dtype, pin_memory=True),
                    torch.empty(shape, dtype=dtype, pin_memory=True))

    @classmethod
    def allocate(
        cls,
        *,
        index: Any,
        groups: int,
        head_dim: int,
        static_tokens: int,
        max_new_tokens: int,
        spill_chunk: int,
        page_size: int,
        pages_per_cluster: int,
        retrieval_budget: float,
        maint_stream: Any,
        executor: ThreadPoolExecutor,
        page_pair=None,
    ) -> "GeneratedMaintenanceState":
        device = index.centroids.device
        dtype = index.list_keys.dtype
        n_clusters = int(index.centroids.shape[1])
        total_pages = compute_delta_total_pages(
            max_new_tokens=max_new_tokens,
            n_clusters=n_clusters,
            page_size=page_size,
        )
        delta_budget = compute_delta_budget(
            max_new_tokens=max_new_tokens,
            retrieval_budget=retrieval_budget,
            page_size=page_size,
        )
        delta_pages_per_cluster = min(max(1, int(pages_per_cluster)), total_pages)
        use_pin = device.type == "cuda"

        def _host(shape, dt, fill=None):
            t = torch.empty(shape, dtype=dt, pin_memory=use_pin)
            if fill is not None:
                t.fill_(fill)
            return t

        def _dev(shape, dt, fill=None):
            t = torch.empty(shape, dtype=dt, device=device).contiguous()
            if fill is not None:
                t.fill_(fill)
            return t

        effective_counts = index.cluster_sizes.to(device=device, dtype=torch.int32).contiguous().clone()
        # The CUDA router skips masked centroids, including empty and padding slots.
        centroid_mask = (effective_counts == 0).contiguous()

        shape = (groups, total_pages, page_size, head_dim)
        if page_pair is None:
            page_pair = (_host(shape, dtype), _host(shape, dtype))
        elif any(t.shape != shape or t.dtype != dtype or not t.is_pinned() for t in page_pair):
            raise ValueError("invalid preallocated generated KV pages")
        return cls(
            spill_chunk=int(spill_chunk),
            static_tokens=int(static_tokens),
            page_size=int(page_size),
            delta_pages_per_cluster=delta_pages_per_cluster,
            delta_budget=delta_budget,
            dev_cluster_tails=_dev((groups, n_clusters), torch.int32, -1),
            dev_page_prev=_dev((groups, total_pages), torch.int32, -1),
            dev_page_sizes=_dev((groups, total_pages), torch.int32, 0),
            dev_overflow_flags=_dev((groups,), torch.int32, 0),
            dev_effective_counts=effective_counts,
            dev_centroid_mask=centroid_mask,
            dev_staging_keys=_dev((groups, spill_chunk, head_dim), dtype),
            dev_staging_values=_dev((groups, spill_chunk, head_dim), dtype),
            dev_assignments=_dev((groups, spill_chunk), torch.int32, 0),
            dev_out_cluster_ids=_dev((groups, spill_chunk), torch.int32, -1),
            dev_out_cluster_tails=_dev((groups, spill_chunk), torch.int32, -1),
            dev_out_page_ids=_dev((groups, spill_chunk), torch.int32, -1),
            dev_out_page_prev=_dev((groups, spill_chunk), torch.int32, -1),
            dev_out_page_sizes=_dev((groups, spill_chunk), torch.int32, 0),
            dev_compact_keys=_dev((groups, spill_chunk, 1, head_dim), dtype),
            dev_compact_values=_dev((groups, spill_chunk, 1, head_dim), dtype),
            page_keys=page_pair[0],
            page_values=page_pair[1],
            host_assignments=_host((groups, spill_chunk), torch.int32, 0),
            host_staging_keys=_host((groups, spill_chunk, head_dim), dtype),
            host_staging_values=_host((groups, spill_chunk, head_dim), dtype),
            host_cluster_heads=_host((groups, n_clusters), torch.int32, -1),
            host_cluster_tails=_host((groups, n_clusters), torch.int32, -1),
            host_page_prev=_host((groups, total_pages), torch.int32, -1),
            host_page_sizes=_host((groups, total_pages), torch.int32, 0),
            host_next_pages=_host((groups,), torch.int32, 0),
            host_out_cluster_ids=_host((groups, spill_chunk), torch.int32, -1),
            host_out_cluster_heads=_host((groups, spill_chunk), torch.int32, -1),
            host_out_cluster_tails=_host((groups, spill_chunk), torch.int32, -1),
            host_out_page_ids=_host((groups, spill_chunk), torch.int32, -1),
            host_out_page_prev=_host((groups, spill_chunk), torch.int32, -1),
            host_out_page_sizes=_host((groups, spill_chunk), torch.int32, 0),
            maint_stream=maint_stream,
            executor=executor,
        )

    def gather_delta_pages(self, adaptive_ops, workspace, selected_clusters: torch.Tensor) -> None:
        """Append published generated delta pages for selected clusters."""
        groups, stride, _, head_dim = workspace.execution_keys.shape
        dst_keys = workspace.execution_keys.view(groups, stride, head_dim)
        dst_values = workspace.execution_values.view(groups, stride, head_dim)
        adaptive_ops.gather_selected(
            selected_clusters,
            self.dev_cluster_tails,
            self.dev_page_prev,
            self.dev_page_sizes,
            self.page_keys,
            self.page_values,
            dst_keys,
            dst_values,
            workspace.valid_lengths,
            self.dev_overflow_flags,
            self.delta_pages_per_cluster,
            self.delta_budget,
            include_delta_pages=True,
        )

    def on_decode_step(self, adaptive_ops, workspace, index) -> None:
        """Advance step counter, commit finished background packs, and spill asynchronously.

        Must be called on the decode stream *between* step executions (outside
        CUDA Graph capture/replay) so graph addresses stay fixed and normal
        steps pay zero routing or centroid-update overhead.
        """
        self.unspilled_tokens += 1
        max_active = 2 * self.spill_chunk

        if self._in_flight is not None:
            must_commit = self.unspilled_tokens >= max_active - 1
            if must_commit or (not self.fixed_commit and self._in_flight.done()):
                self._commit_in_flight(adaptive_ops, workspace, index)

        if self._in_flight is None and self.unspilled_tokens >= self.spill_chunk:
            self._launch_spill(adaptive_ops, workspace, index)

    def _launch_spill(self, adaptive_ops, workspace, index) -> None:
        s0 = self.static_tokens
        s1 = s0 + self.spill_chunk
        keys, values = workspace.base.prefix_kv
        is_cuda = keys.is_cuda
        d2h_event = None

        if is_cuda and self.maint_stream is not None:
            ready_event = torch.cuda.Event()
            ready_event.record(torch.cuda.current_stream(keys.device))
            self.maint_stream.wait_event(ready_event)
            stream_ctx = torch.cuda.stream(self.maint_stream)
        else:
            stream_ctx = nullcontext()

        with stream_ctx:
            self.dev_staging_keys.copy_(keys[:, s0:s1, 0, :])
            self.dev_staging_values.copy_(values[:, s0:s1, 0, :])
            adaptive_ops.route_generated_tokens(
                self.dev_staging_keys,
                index.centroids,
                self.dev_centroid_mask,
                self.dev_assignments,
                immediate_update=False,
            )
            self.host_assignments.copy_(self.dev_assignments, non_blocking=is_cuda)
            self.host_staging_keys.copy_(self.dev_staging_keys, non_blocking=is_cuda)
            self.host_staging_values.copy_(self.dev_staging_values, non_blocking=is_cuda)
            if is_cuda and self.maint_stream is not None:
                d2h_event = torch.cuda.Event()
                d2h_event.record(self.maint_stream)

        @torch.inference_mode()
        def _pack_worker() -> None:
            if d2h_event is not None:
                d2h_event.synchronize()
            adaptive_ops.pack_generated_pages(
                self.host_assignments,
                self.host_staging_keys,
                self.host_staging_values,
                self.page_keys,
                self.page_values,
                self.host_cluster_heads,
                self.host_cluster_tails,
                self.host_page_prev,
                self.host_page_sizes,
                self.host_next_pages,
                self.host_out_cluster_ids,
                self.host_out_cluster_heads,
                self.host_out_cluster_tails,
                self.host_out_page_ids,
                self.host_out_page_prev,
                self.host_out_page_sizes,
            )

        self._spilled_chunks += 1
        self._in_flight = self.executor.submit(_pack_worker)

    def _commit_in_flight(self, adaptive_ops, workspace, index) -> None:
        future = self._in_flight
        self._in_flight = None
        if future is None:
            return
        future.result()

        keys, values = workspace.base.prefix_kv
        is_cuda = keys.is_cuda
        self.dev_out_cluster_ids.copy_(self.host_out_cluster_ids, non_blocking=is_cuda)
        self.dev_out_cluster_tails.copy_(self.host_out_cluster_tails, non_blocking=is_cuda)
        self.dev_out_page_ids.copy_(self.host_out_page_ids, non_blocking=is_cuda)
        self.dev_out_page_prev.copy_(self.host_out_page_prev, non_blocking=is_cuda)
        self.dev_out_page_sizes.copy_(self.host_out_page_sizes, non_blocking=is_cuda)

        adaptive_ops.publish_generated_commit(
            self.dev_out_cluster_ids,
            self.dev_out_cluster_tails,
            self.dev_out_page_ids,
            self.dev_out_page_prev,
            self.dev_out_page_sizes,
            self.dev_staging_keys,
            self.dev_assignments,
            self.dev_cluster_tails,
            self.dev_page_prev,
            self.dev_page_sizes,
            index.centroids,
            self.dev_effective_counts,
            metadata_only=False,
        )

        # Compact the remaining unspilled tail [static + spill_chunk .. static + unspilled)
        # down to [static .. static + tail) via a non-overlapping scratch buffer.
        tail = self.unspilled_tokens - self.spill_chunk
        s0 = self.static_tokens
        s1 = s0 + self.spill_chunk
        if tail > 0:
            self.dev_compact_keys[:, :tail].copy_(keys[:, s1 : s1 + tail])
            self.dev_compact_values[:, :tail].copy_(values[:, s1 : s1 + tail])
            keys[:, s0 : s0 + tail].copy_(self.dev_compact_keys[:, :tail])
            values[:, s0 : s0 + tail].copy_(self.dev_compact_values[:, :tail])

        workspace.prefix_length.sub_(self.spill_chunk)
        workspace.recent_counts.sub_(self.spill_chunk)
        workspace.base.recent_length = max(0, workspace.base.recent_length - self.spill_chunk)
        self.unspilled_tokens = tail
        self._committed_chunks += 1

    def close(self) -> None:
        """Wait for any in-flight pack worker so pinned buffers are safe to free."""
        future = self._in_flight
        self._in_flight = None
        if future is not None:
            try:
                future.result()
            except Exception:
                pass
