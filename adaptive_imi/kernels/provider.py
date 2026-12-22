"""Kernel provider interfaces and default CUDA provider."""

from typing import Optional, Protocol

import torch

from ..config.model import ModelConfig
from ..config.request import RequestContext
from ..index.builder import GpuIMIIndexBuilder
from .attention_registry import AttentionOpsRegistry
from .bundle import KernelBundle
from .contracts import AdaptiveIMIOps, AttentionOps, ModelOps, SamplingOps


class KernelProvider(Protocol):
    """Factory for constructing replaceable high-performance kernels."""

    def build(
        self,
        model_config: ModelConfig,
        request: RequestContext,
        *,
        dtype: Optional[torch.dtype] = None,
        require_adaptive_imi: bool = False,
        require_index_builder: bool = False,
    ) -> KernelBundle:
        ...


class NativeCudaKernelProvider:
    """Default provider using FlashInfer, FlashAttention and native CUDA ops."""

    def __init__(
        self,
        *,
        model_ops: Optional[ModelOps] = None,
        attention_ops: Optional[AttentionOps] = None,
        sampling_ops: Optional[SamplingOps] = None,
        adaptive_imi_ops: Optional[AdaptiveIMIOps] = None,
        index_builder: Optional[GpuIMIIndexBuilder] = None,
        attention_kernel: Optional[str] = None,
        attention_registry: Optional[AttentionOpsRegistry] = None,
    ) -> None:
        if attention_ops is not None and attention_kernel is not None:
            raise ValueError("provide attention_ops or attention_kernel, not both")
        self._model_ops = model_ops
        self._attention_ops = attention_ops
        self._attention_kernel = attention_kernel or "fa2"
        self._attention_registry = attention_registry or AttentionOpsRegistry()
        self._sampling_ops = sampling_ops
        self._adaptive_imi_ops = adaptive_imi_ops
        self._index_builder = index_builder

    def build(
        self,
        model_config: ModelConfig,
        request: RequestContext,
        *,
        dtype: Optional[torch.dtype] = None,
        require_adaptive_imi: bool = False,
        require_index_builder: bool = False,
    ) -> KernelBundle:
        from .model_ops import FlashInferModelOps
        from .sampling_ops import FlashInferSamplingOps

        model_ops = self._model_ops or FlashInferModelOps()
        attention_ops = (
            self._attention_ops
            if self._attention_ops is not None
            else self._attention_registry.create(self._attention_kernel)
        )
        sampling_ops = self._sampling_ops or FlashInferSamplingOps()
        adaptive_imi_ops = self._adaptive_imi_ops
        if adaptive_imi_ops is None and require_adaptive_imi:
            from .native_adaptive_imi_ops import NativeAdaptiveIMIOps

            adaptive_imi_ops = NativeAdaptiveIMIOps()
        index_builder = self._index_builder
        if index_builder is None and require_index_builder:
            from ..index.native_builder import NativeGpuIMIIndexBuilder

            index_builder = NativeGpuIMIIndexBuilder()

        bundle = KernelBundle(
            model=model_ops,
            attention=attention_ops,
            sampling=sampling_ops,
            adaptive_imi=adaptive_imi_ops,
            index_builder=index_builder,
        )
        bundle.validate_for(
            model_config,
            request,
            dtype=dtype,
            require_adaptive_imi=require_adaptive_imi,
            require_index_builder=require_index_builder,
        )
        return bundle
