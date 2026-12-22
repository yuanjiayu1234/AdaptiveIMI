"""Stable output metadata for one built AdaptiveIMI layer."""

from dataclasses import dataclass

import torch


@dataclass
class LayerIndex:
    """Index and reordered middle KV for one Transformer layer."""

    list_keys: torch.Tensor
    list_values: torch.Tensor
    centroids: torch.Tensor
    cluster_sizes: torch.Tensor
    cluster_offsets: torch.Tensor
    cluster_counts: torch.Tensor
    token_counts: torch.Tensor
    token_ids_by_cluster: torch.Tensor
    centroid_mask: torch.Tensor | None = None

    def validate(self, *, batch_size: int, kv_heads: int, head_dim: int) -> None:
        rows = int(batch_size) * int(kv_heads)
        if self.centroids.is_cuda:
            for name, tensor in (("list_keys", self.list_keys), ("list_values", self.list_values)):
                if tensor.device.type != "cpu" or not tensor.is_pinned():
                    raise ValueError(f"{name} must be pinned CPU memory for native UVA gather")
                if not tensor.is_contiguous():
                    raise ValueError(f"{name} must be contiguous for native UVA gather")
        if self.list_keys.shape != self.list_values.shape:
            raise ValueError("indexed list key/value shapes must match")
        if self.list_keys.ndim != 4 or tuple(self.list_keys.shape[:2]) != (batch_size, kv_heads):
            raise ValueError("indexed list KV must have shape [batch, kv_heads, tokens, head_dim]")
        if int(self.list_keys.shape[-1]) != head_dim:
            raise ValueError("indexed list head_dim mismatch")
        if self.centroids.ndim != 3 or int(self.centroids.shape[0]) != rows:
            raise ValueError("centroids must have shape [batch * kv_heads, clusters, head_dim]")
        if self.cluster_sizes.ndim != 2 or int(self.cluster_sizes.shape[0]) != rows:
            raise ValueError("cluster_sizes row count mismatch")
        if (
            self.cluster_offsets.ndim != 2
            or int(self.cluster_offsets.shape[0]) != rows
            or int(self.cluster_offsets.shape[1]) != int(self.cluster_sizes.shape[1]) + 1
        ):
            raise ValueError("cluster_offsets must have one more column than cluster_sizes")
        if self.token_counts.numel() != rows or self.cluster_counts.numel() != rows:
            raise ValueError("token and cluster counts must be per batch*kv_head row")
