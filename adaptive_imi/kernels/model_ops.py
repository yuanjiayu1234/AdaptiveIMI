"""FlashInfer model-operation adapter."""

from typing import Any

import torch

from .capabilities import KernelCapabilities


class FlashInferModelOps:
    """Wraps FlashInfer model primitives without Python fallback."""

    def __init__(self) -> None:
        try:
            import flashinfer
        except Exception as exc:
            raise RuntimeError(
                "FlashInferModelOps requires the flashinfer package; "
                "no slow Python fallback is available."
            ) from exc
        self._flashinfer = flashinfer
        self.capabilities = KernelCapabilities(name="flashinfer-model-ops")

    def rms_norm(self, hidden_states: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        try:
            return self._flashinfer.rmsnorm(hidden_states, weight, eps)
        except Exception as exc:
            raise RuntimeError("FlashInfer RMSNorm invocation failed") from exc

    def apply_rope(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        positions: torch.Tensor,
        rope_state: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if rope_state is None:
            raise ValueError("rope_state is required for FlashInfer RoPE")
        cos_sin_cache = rope_state.cos_sin_cache
        head_dim = int(rope_state.head_dim)
        try:
            self._flashinfer.rope.apply_rope_with_cos_sin_cache_inplace(
                positions,
                query,
                key,
                head_dim,
                cos_sin_cache,
                True,
            )
        except Exception as exc:
            raise RuntimeError("FlashInfer RoPE invocation failed") from exc
        return query, key

    def activation(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if hidden_states.shape[-1] % 2 != 0:
            raise ValueError("FlashInfer silu_and_mul requires an even last dimension")
        output = torch.empty(
            (*hidden_states.shape[:-1], hidden_states.shape[-1] // 2),
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )
        try:
            self._flashinfer.activation.silu_and_mul(hidden_states, output)
        except Exception as exc:
            raise RuntimeError("FlashInfer activation invocation failed") from exc
        return output
