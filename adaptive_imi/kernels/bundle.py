"""Composable high-performance kernel bundle."""

from dataclasses import dataclass
from typing import Optional

import torch

from ..config.model import ModelConfig
from ..config.request import RequestContext
from ..index.builder import GpuIMIIndexBuilder
from .contracts import AdaptiveIMIOps, AttentionOps, ModelOps, SamplingOps


@dataclass(frozen=True)
class KernelBundle:
    """Concrete kernels selected for one runtime.

    The bundle is deliberately small: model code receives ``model`` ops,
    attention backends receive ``attention`` and optional ``adaptive_imi`` ops,
    and the engine receives ``sampling`` ops. Replacing a CUDA implementation
    only requires constructing another bundle with the same contracts.
    """

    model: ModelOps
    attention: AttentionOps
    sampling: SamplingOps
    adaptive_imi: Optional[AdaptiveIMIOps] = None
    index_builder: Optional[GpuIMIIndexBuilder] = None

    def validate_for(
        self,
        model_config: ModelConfig,
        request: RequestContext,
        *,
        dtype: Optional[torch.dtype] = None,
        require_adaptive_imi: bool = False,
        require_index_builder: bool = False,
    ) -> None:
        """Validate all advertised kernel capabilities for a request."""
        request.validate()
        for op in (
            self.model,
            self.attention,
            self.sampling,
            self.adaptive_imi,
            self.index_builder,
        ):
            if op is None:
                continue
            capabilities = getattr(op, "capabilities", None)
            if capabilities is not None:
                capabilities.validate(
                    model_config,
                    device=request.device,
                    dtype=dtype,
                    batch_size=request.batch_size,
                )
        if require_adaptive_imi and self.adaptive_imi is None:
            raise RuntimeError("AdaptiveIMI backend requires native AdaptiveIMI CUDA ops")
        if require_index_builder and self.index_builder is None:
            raise RuntimeError("AdaptiveIMI backend requires a GPU index builder")
