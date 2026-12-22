"""High-performance kernel contracts and providers.

The package does not contain slow Python implementations. The default provider
wraps FlashAttention, FlashInfer and the native AdaptiveIMI CUDA extensions.
"""

from .bundle import KernelBundle
from .capabilities import KernelCapabilities
from .attention_ops import FlashAttentionOps
from .attention_registry import AttentionOpsRegistry
from .model_ops import FlashInferModelOps
from .native_adaptive_imi_ops import NativeAdaptiveIMIOps
from .provider import KernelProvider, NativeCudaKernelProvider
from .sampling_ops import FlashInferSamplingOps
from ..index.builder import GpuIMIIndexBuilder, IndexBuildConfig

__all__ = [
    "FlashAttentionOps",
    "AttentionOpsRegistry",
    "FlashInferModelOps",
    "FlashInferSamplingOps",
    "GpuIMIIndexBuilder",
    "IndexBuildConfig",
    "KernelBundle",
    "KernelCapabilities",
    "KernelProvider",
    "NativeAdaptiveIMIOps",
    "NativeCudaKernelProvider",
]
