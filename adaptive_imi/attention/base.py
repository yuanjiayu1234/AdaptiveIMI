"""Attention backend contract."""

from dataclasses import dataclass
from typing import Any, Protocol

import torch

from ..config.model import ModelConfig
from ..config.request import RequestContext


@dataclass(frozen=True)
class AttentionBackendCapabilities:
    graph_decode: bool = False
    chunked_prefill: bool = False
    equal_length_prompts: bool = True


class AttentionBackend(Protocol):
    """Backend interface shared by full and sparse attention implementations."""

    def create_session(
        self,
        model_config: ModelConfig,
        request: RequestContext,
    ) -> Any:
        """Create opaque request-scoped backend state."""
        ...

    def forward_prefill(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        *,
        layer_idx: int,
        session: Any,
    ) -> torch.Tensor:
        """Compute attention for a prefill chunk."""
        ...

    def forward_decode(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        *,
        layer_idx: int,
        session: Any,
    ) -> torch.Tensor:
        """Update current-token KV, retrieve history and compute attention."""
        ...

    def finalize_prefill(self, session: Any) -> None:
        """Finish index construction and publish prefill metadata."""
        ...

    def prepare_decode(self, session: Any) -> None:
        """Allocate or activate decode-side buffers."""
        ...

    def close_session(self, session: Any) -> None:
        """Release all request-scoped resources deterministically."""
        ...
