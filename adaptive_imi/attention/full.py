"""FlashAttention full-attention backend."""

from dataclasses import dataclass
from typing import Any

import torch

from ..cache.full import FullKVCache
from ..config.model import ModelConfig
from ..config.request import RequestContext
from ..kernels.bundle import KernelBundle
from ..kernels.provider import KernelProvider, NativeCudaKernelProvider
from .base import AttentionBackendCapabilities


@dataclass
class FullAttentionSession:
    cache: FullKVCache
    kernels: KernelBundle

    def close(self) -> None:
        self.cache.close()


class FullAttentionBackend:
    """Dense baseline using only the selected high-performance attention op."""

    name = "full"
    capabilities = AttentionBackendCapabilities(graph_decode=True, chunked_prefill=True)

    def __init__(
        self,
        *,
        kernel_provider: KernelProvider | None = None,
        kernels: KernelBundle | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        self.kernel_provider = kernel_provider or NativeCudaKernelProvider()
        self.kernels = kernels
        self.dtype = dtype

    def create_session(self, model_config: ModelConfig, request: RequestContext) -> Any:
        request.validate()
        kernels = self.kernels or self.kernel_provider.build(
            model_config,
            request,
            dtype=self.dtype,
            require_adaptive_imi=False,
        )
        kernels.validate_for(model_config, request, dtype=self.dtype)
        cache = FullKVCache(model_config, request, dtype=self.dtype)
        try:
            cache.begin_prefill(input_lengths=list(request.input_lengths))
        except Exception:
            cache.close()
            raise
        return FullAttentionSession(cache=cache, kernels=kernels)

    def forward_prefill(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        *,
        layer_idx: int,
        session: FullAttentionSession,
    ) -> torch.Tensor:
        self._validate_session(session)
        output = session.kernels.attention.prefill(query, key, value, causal=True)
        session.cache.store_prefill(layer_idx=layer_idx, key=key, value=value)
        return output

    def forward_prefill_chunk(self, query, key, value, *, layer_idx, session, start, end, total):
        self._validate_session(session)
        keys, values = session.cache.append_prefill_chunk(
            layer_idx=layer_idx, key=key, value=value, start=start, end=end, total=total)
        return session.kernels.attention.prefill(query, keys, values, causal=True)

    def forward_decode(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        *,
        layer_idx: int,
        session: FullAttentionSession,
    ) -> torch.Tensor:
        self._validate_session(session)
        state = session.cache.begin_decode(layer_idx=layer_idx, key=key, value=value)
        output = session.kernels.attention.decode(
            query=query,
            key=key,
            value=value,
            key_cache=state.key_cache,
            value_cache=state.value_cache,
            cache_seqlens=state.cache_seqlens,
        )
        session.cache.commit_decode(layer_idx=layer_idx)
        return output

    def finalize_prefill(self, session: FullAttentionSession) -> None:
        self._validate_session(session)

    def prepare_decode(self, session: FullAttentionSession) -> None:
        self._validate_session(session)
        session.cache.prepare_decode()

    def close_session(self, session: FullAttentionSession) -> None:
        session.close()

    @staticmethod
    def _validate_session(session: FullAttentionSession) -> None:
        if not isinstance(session, FullAttentionSession):
            raise TypeError("FullAttentionBackend received an incompatible session")
