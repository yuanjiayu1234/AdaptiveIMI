"""Kernel capability metadata and strict validation."""

from dataclasses import dataclass
from typing import Optional

import torch

from ..config.model import ModelConfig


@dataclass(frozen=True)
class KernelCapabilities:
    """Features supported by one concrete kernel implementation."""

    name: str
    requires_cuda: bool = True
    supports_float16: bool = True
    supports_bfloat16: bool = True
    supports_gqa: bool = True
    supports_batch: bool = True
    supported_head_dims: Optional[tuple[int, ...]] = None

    def validate(
        self,
        model_config: ModelConfig,
        *,
        device: str,
        dtype: Optional[torch.dtype] = None,
        batch_size: Optional[int] = None,
    ) -> None:
        """Fail early when a kernel cannot support the requested model."""
        if self.requires_cuda and not str(device).startswith("cuda"):
            raise RuntimeError(f"{self.name} requires a CUDA device, got {device!r}")
        if not self.supports_batch and batch_size is not None and int(batch_size) != 1:
            raise RuntimeError(f"{self.name} supports batch_size=1 only")
        if self.supported_head_dims and model_config.head_dim not in self.supported_head_dims:
            raise RuntimeError(
                f"{self.name} does not support head_dim={model_config.head_dim}; "
                f"supported={self.supported_head_dims}"
            )
        if model_config.num_attention_heads % model_config.num_key_value_heads != 0:
            raise ValueError(
                "num_attention_heads must be divisible by num_key_value_heads for GQA"
            )
        if not self.supports_gqa and (
            model_config.num_attention_heads != model_config.num_key_value_heads
        ):
            raise RuntimeError(f"{self.name} does not support GQA")
        if dtype is torch.float16 and not self.supports_float16:
            raise RuntimeError(f"{self.name} does not support float16")
        if dtype is torch.bfloat16 and not self.supports_bfloat16:
            raise RuntimeError(f"{self.name} does not support bfloat16")
