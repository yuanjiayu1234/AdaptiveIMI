"""Small kernel contracts used by model and attention implementations."""

from typing import Any, Protocol

import torch


class ModelOps(Protocol):
    """High-performance model primitives."""

    def rms_norm(self, hidden_states: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        ...

    def apply_rope(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        positions: torch.Tensor,
        rope_state: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ...

    def activation(self, hidden_states: torch.Tensor) -> torch.Tensor:
        ...


class AttentionOps(Protocol):
    """FlashAttention-compatible prefill and decode operations."""

    def prefill(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        *,
        causal: bool,
    ) -> torch.Tensor:
        ...

    def decode(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        cache_seqlens: torch.Tensor,
    ) -> torch.Tensor:
        ...


class AdaptiveIMIOps(Protocol):
    """Native CUDA operations specific to AdaptiveIMI retrieval/cache logic."""

    def query_cluster_similarity(
        self,
        query_grouped: torch.Tensor,
        centroids: torch.Tensor,
        output: torch.Tensor,
    ) -> torch.Tensor:
        ...

    def select_clusters(
        self,
        topk_indices: torch.Tensor,
        cluster_sizes: torch.Tensor,
        *,
        token_budget: int,
        padding_cluster_id: int,
        output: torch.Tensor,
    ) -> torch.Tensor:
        ...

    def build_cache_aware_plan(self, *args: Any, **kwargs: Any) -> Any:
        ...

    def gather_static(self, *args: Any, **kwargs: Any) -> None:
        ...

    def gather_selected(self, *args: Any, **kwargs: Any) -> None:
        ...

    def gather_miss(self, *args: Any, **kwargs: Any) -> None:
        ...

    def gather_hits(self, *args: Any, **kwargs: Any) -> None:
        ...

    def recent_device(self, *args: Any, **kwargs: Any) -> None:
        ...

    def append_recent_inplace(self, *args: Any, **kwargs: Any) -> None:
        ...

    def route_generated_tokens(self, *args: Any, **kwargs: Any) -> None:
        ...

    def pack_generated_pages(self, *args: Any, **kwargs: Any) -> None:
        ...

    def publish_generated_commit(self, *args: Any, **kwargs: Any) -> None:
        ...


class SamplingOps(Protocol):
    """High-performance logits sampling."""

    def sample(
        self,
        logits: torch.Tensor,
        *,
        temperature: float,
        top_p: float,
        top_k: int,
        seed: torch.Tensor | None = None,
        offset: torch.Tensor | None = None,
    ) -> torch.Tensor:
        ...
