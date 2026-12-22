"""KV cache interface."""

from typing import Any, Protocol

import torch


class KVCache(Protocol):
    """Request-scoped cache contract used by attention backends."""

    def begin_prefill(self, *, input_lengths: list[int]) -> None:
        """Initialize prefill state."""
        ...

    def update_prefill(
        self,
        *,
        layer_idx: int,
        key: torch.Tensor,
        value: torch.Tensor,
        token_range: tuple[int, int],
        batch_indices: torch.Tensor | None = None,
    ) -> None:
        """Store a batch-shaped prefill chunk and submit index work if needed."""
        ...

    def finish_prefill_layer(self, *, layer_idx: int) -> None:
        """Finalize one layer's prompt KV and index metadata."""
        ...

    def update_decode(
        self,
        *,
        layer_idx: int,
        key: torch.Tensor,
        value: torch.Tensor,
        batch_indices: torch.Tensor | None = None,
    ) -> None:
        """Append current generated-token KV for one or more sequences."""
        ...

    def prepare_decode(self) -> None:
        """Allocate and initialize decode-side state."""
        ...

    def close(self) -> None:
        """Release CPU, GPU and background-worker resources."""
        ...
