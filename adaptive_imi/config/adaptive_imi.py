"""Public AdaptiveIMI configuration.

Keep this object small and stable. Low-level CUDA, memory-pool and profiling
knobs should be added only when they are required by a real public use case.
"""

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class AdaptiveIMIConfig:
    """Configuration for the AdaptiveIMI attention backend."""

    retrieval_budget: float = 0.1
    # The device page cache is sized from free memory when decode is prepared.
    # cache_pages requests an exact size instead; cache_memory_bytes caps the
    # budget and cache_reserve_bytes is left free for everything else.
    cache_pages: Optional[int] = None
    cache_memory_bytes: Optional[int] = None
    cache_reserve_bytes: int = 512 * 1024**2
    # Share of the page cache protected for clusters that were hit again.
    cache_hot_ratio: float = 0.5
    # The pinned host pool holding reordered prompt KV grows to what requests
    # need; this optionally caps what they may hold at once.
    host_pool_bytes: Optional[int] = None
    k_policy: str = "legacy"
    candidate_mode: str = "legacy"
    page_size: int = 8
    pages_per_cluster: int = 2
    buffer_cluster_num: int = 32
    static_prefix_tokens: int = 4
    static_suffix_tokens: int = 64
    min_sparse_context_length: int = 2048

    # ``auto`` should use learned metadata when available and otherwise use a
    # deterministic RoPE-pair partition.
    partition: str = "auto"
    partition_path: Optional[str] = None
    subspace_parts: int = 8
    target_cluster_size: int = 16
    kmeans_iters: int = 10

    # Layers whose index build may still be in flight behind the model's prefill.
    prefill_max_pending: int = 2
    # Chunk size for asynchronous generated-KV routing/packing during long
    # decode (active when max_new_tokens > 2 * generated_spill_chunk).
    # Set to None to disable online generated-KV maintenance.
    generated_spill_chunk: Optional[int] = 64
    # Publish on a fixed decode step independent of pack worker completion.
    generated_fixed_commit: bool = False

    def validate(self) -> None:
        """Validate configuration and reject unsupported combinations."""
        if type(self.prefill_max_pending) is not int or self.prefill_max_pending <= 0:
            raise ValueError("prefill_max_pending must be positive")
        if self.host_pool_bytes is not None and (
                type(self.host_pool_bytes) is not int or self.host_pool_bytes <= 0):
            raise ValueError("host_pool_bytes must be a positive integer")
        if self.k_policy not in {"legacy", "adaptive"}:
            raise ValueError("k_policy must be legacy or adaptive")
        if self.candidate_mode not in {"legacy", "all"}:
            raise ValueError("candidate_mode must be legacy or all")
        if self.cache_pages is not None and (type(self.cache_pages) is not int or self.cache_pages <= 0):
            raise ValueError("cache_pages must be a positive integer")
        if self.cache_memory_bytes is not None and (
                type(self.cache_memory_bytes) is not int or self.cache_memory_bytes <= 0):
            raise ValueError("cache_memory_bytes must be a positive integer")
        if type(self.cache_reserve_bytes) is not int or self.cache_reserve_bytes < 0:
            raise ValueError("cache_reserve_bytes must be a non-negative integer")
        if not 0 < self.cache_hot_ratio < 1:
            raise ValueError("cache_hot_ratio must be in (0, 1)")
        if self.subspace_parts != 8:
            raise ValueError("native index builder requires exactly 8 subspaces")
        if self.partition == "raw_sequential":
            raise NotImplementedError("raw_sequential partition is not implemented")
        if not 0 < self.retrieval_budget <= 1:
            raise ValueError("retrieval_budget must be in (0, 1]")
        if self.page_size != 8:
            raise ValueError("native AdaptiveIMI kernels require page_size=8")
        if self.pages_per_cluster <= 0:
            raise ValueError("pages_per_cluster must be positive")
        if self.buffer_cluster_num <= 0:
            raise ValueError("buffer_cluster_num must be positive")
        if self.static_prefix_tokens < 0 or self.static_suffix_tokens < 0:
            raise ValueError("static prefix/suffix token counts must be non-negative")
        if self.min_sparse_context_length < 0:
            raise ValueError("min_sparse_context_length must be non-negative")
        if self.partition not in {"auto", "learned", "sequential_rope_pairs", "raw_sequential"}:
            raise ValueError(
                "partition must be one of: auto, learned, "
                "sequential_rope_pairs, raw_sequential"
            )
        if self.partition == "learned" and not self.partition_path:
            raise ValueError("partition_path is required when partition='learned'")
        if self.target_cluster_size <= 0 or self.kmeans_iters <= 0:
            raise ValueError("target_cluster_size and kmeans_iters must be positive")
        if type(self.generated_fixed_commit) is not bool:
            raise ValueError("generated_fixed_commit must be a bool")
        if self.generated_spill_chunk is not None and (
            type(self.generated_spill_chunk) is not int or self.generated_spill_chunk <= 0
        ):
            raise ValueError("generated_spill_chunk must be a positive integer or None")
