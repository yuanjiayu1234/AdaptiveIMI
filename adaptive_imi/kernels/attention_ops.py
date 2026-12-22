"""FlashAttention adapter."""

import torch

from .capabilities import KernelCapabilities


class FlashAttentionOps:
    """Wraps FlashAttention prefill and KV-cache decode kernels."""

    def __init__(self) -> None:
        try:
            from flash_attn import flash_attn_func, flash_attn_with_kvcache
        except Exception as exc:
            raise RuntimeError(
                "FlashAttentionOps requires flash-attn; "
                "no slow Python fallback is available."
            ) from exc
        self._prefill_kernel = flash_attn_func
        self._decode_kernel = flash_attn_with_kvcache
        self.capabilities = KernelCapabilities(name="flash-attention")

    @staticmethod
    def _validate_qkv(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> None:
        if not query.is_cuda or not key.is_cuda or not value.is_cuda:
            raise RuntimeError("FlashAttentionOps requires CUDA Q/K/V tensors")
        if query.ndim != 4 or key.ndim != 4 or value.ndim != 4:
            raise ValueError("FlashAttention Q/K/V tensors must be rank 4")
        if key.shape != value.shape:
            raise ValueError("FlashAttention K and V shapes must match")
        if query.shape[0] != key.shape[0] or query.shape[-1] != key.shape[-1]:
            raise ValueError("FlashAttention Q/K/V batch and head_dim mismatch")

    def prefill(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        *,
        causal: bool,
    ) -> torch.Tensor:
        self._validate_qkv(query, key, value)
        try:
            return self._prefill_kernel(q=query, k=key, v=value, causal=causal)
        except Exception as exc:
            raise RuntimeError("FlashAttention prefill invocation failed") from exc

    def decode(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        cache_seqlens: torch.Tensor,
    ) -> torch.Tensor:
        self._validate_qkv(query, key, value)
        if key_cache.ndim != 4 or value_cache.ndim != 4:
            raise ValueError("FlashAttention KV caches must be rank 4")
        if key_cache.shape != value_cache.shape:
            raise ValueError("FlashAttention KV cache shapes must match")
        if key_cache.shape[0] != query.shape[0] or key_cache.shape[-1] != query.shape[-1]:
            raise ValueError("FlashAttention cache batch and head_dim mismatch")
        if query.shape[1] != 1:
            raise ValueError("FlashAttention decode expects query sequence length 1")
        if not cache_seqlens.is_cuda:
            raise RuntimeError("FlashAttention decode requires CUDA cache_seqlens")
        try:
            return self._decode_kernel(
                q=query,
                k_cache=key_cache,
                v_cache=value_cache,
                k=key,
                v=value,
                cache_seqlens=cache_seqlens,
            )
        except Exception as exc:
            raise RuntimeError("FlashAttention decode invocation failed") from exc
