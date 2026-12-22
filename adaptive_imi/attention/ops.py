"""Attention callback types passed into model adapters."""

from typing import Protocol

import torch


class AttentionOp(Protocol):
    """Model-independent callback for one layer's attention operation.

    The callback captures the backend session, so model adapters do not need
    to know whether KV state is full, paged, indexed or offloaded.
    """

    def __call__(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        *,
        layer_idx: int,
        prefill: bool,
    ) -> torch.Tensor:
        ...
