"""GPU index builder contract."""

from dataclasses import dataclass
from typing import Any, Protocol

import torch

from .layout import PrefillLayout
from .metadata import LayerIndex
from .staging import RawKVStaging
from .host_pool import RequestOutputLeases
from .partition_cache import PartitionTensorCache


@dataclass(frozen=True)
class IndexBuildConfig:
    """One layer build's parameters and the request-owned resources it uses."""

    partition_spec: dict[str, Any]
    staging: RawKVStaging
    output_leases: RequestOutputLeases
    partition_cache: PartitionTensorCache
    # Recorded once the layer's K/V are produced; None when they are not on CUDA.
    raw_source_ready: Any
    k_policy: str = "legacy"
    target_cluster_size: int = 16
    kmeans_iters: int = 10
    explicit_k_values: tuple[int, ...] | None = None
    raw_chunks_preloaded: bool = False

    def validate(self) -> None:
        if self.k_policy not in {"legacy", "adaptive"}:
            raise ValueError("invalid k_policy")
        if self.target_cluster_size <= 0 or self.kmeans_iters <= 0:
            raise ValueError("index build cluster size and iterations must be positive")
        if self.partition_spec is None:
            raise ValueError("GPU AdaptiveIMI index build requires an explicit partition_spec")


class IndexBuildTicket(Protocol):
    """Own sources/leases until completion; finish includes CPU reorder.

    cancel drains in-flight transfers before release. A failed GPU join must
    retain ownership, never make unsafe buffers available for reuse.
    """
    def finish(self) -> LayerIndex:
        ...

    def cancel(self) -> None:
        ...


class GpuIMIIndexBuilder(Protocol):
    """Builds one layer index without owning request/session lifecycle.

    ``enqueue_layer`` submits the GPU work and returns at once; the ticket's
    ``finish`` runs on the prefill pipeline's worker.
    """

    def enqueue_layer(self, *, key: torch.Tensor, value: torch.Tensor,
                      layout: PrefillLayout, config: IndexBuildConfig) -> IndexBuildTicket:
        ...
