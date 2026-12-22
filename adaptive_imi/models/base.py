"""Model adapter contract.

Adapters isolate architecture-specific details such as QKV projection layout,
normalization, RoPE implementation, MLP and weight loading.
"""

from typing import Any, Protocol

import torch

from ..attention.ops import AttentionOp
from ..config.model import ModelConfig


class ModelAdapter(Protocol):
    """Minimal interface required by the inference engine."""

    config: ModelConfig
    tokenizer: Any

    def encode(self, prompts: list[str]) -> torch.Tensor:
        """Convert prompts into a batch of padded token IDs."""
        ...

    def decode(self, token_ids: torch.Tensor) -> list[str]:
        """Convert generated token IDs back to text."""
        ...

    def embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Run token embedding."""
        ...

    def layer_forward(
        self,
        layer_idx: int,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        attention: AttentionOp,
        *,
        prefill: bool,
    ) -> torch.Tensor:
        """Execute one Transformer layer.

        The adapter owns architecture-specific math. It invokes ``attention``
        after producing Q/K/V, and does not inspect backend/cache internals.
        """
        ...

    def final_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Apply final norm and language-model head."""
        ...

    def sample(
        self,
        logits: torch.Tensor,
        sampling_params: Any,
    ) -> torch.Tensor:
        """Sample or select the next token."""
        ...
