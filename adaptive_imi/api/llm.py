"""Simple high-level LLM API.

This is intentionally smaller than a full serving framework. The first
version should support convenient offline generation and leave scheduling,
continuous batching and HTTP serving to later layers.
"""

from typing import Any, Callable, Optional, Sequence

from ..config.adaptive_imi import AdaptiveIMIConfig
from ..engine.engine import InferenceEngine
from ..models.registry import ModelRegistry
from ..attention.registry import create_backend
from ..kernels.provider import NativeCudaKernelProvider
from .outputs import RequestOutput
from .sampling_params import SamplingParams


class LLM:
    """User-facing model wrapper, similar in spirit to ``vllm.LLM``."""

    def __init__(
        self,
        model: Optional[str] = None,
        *,
        tokenizer: Optional[str] = None,
        dtype: str = "auto",
        device: str = "cuda",
        max_model_len: Optional[int] = None,
        prefill_chunk_size: Optional[int] = None,
        joint_decode: bool = False,
        attention_backend: Optional[str] = None,
        imi_config: Optional[AdaptiveIMIConfig] = None,
        method_config: Any = None,
        model_adapter: Any = None,
        backend: Any = None,
        kernel_provider: Any = None,
        **model_kwargs: Any,
    ) -> None:
        self.model = model
        if backend is not None:
            if any(value is not None for value in
                   (attention_backend, imi_config, method_config, kernel_provider)):
                raise ValueError("backend injection conflicts with backend construction options")
        else:
            name = "adaptive_imi" if attention_backend is None else attention_backend
            if method_config is not None and imi_config is not None:
                raise ValueError("method_config and imi_config are aliases; provide one")
            config = method_config if method_config is not None else imi_config
            provider = kernel_provider or NativeCudaKernelProvider()
            backend = create_backend(name, config=config, kernel_provider=provider)
        if model_adapter is None:
            if model is None:
                raise ValueError("model or model_adapter is required")
            model_adapter = ModelRegistry.from_pretrained(
                model,
                tokenizer=tokenizer,
                dtype=dtype,
                device=device,
                **model_kwargs,
            )
        self.engine = InferenceEngine(
            model_adapter,
            backend,
            tokenizer=tokenizer,
            joint_decode=joint_decode,
            max_model_len=max_model_len,
            prefill_chunk_size=prefill_chunk_size,
            device=device,
        )

    def generate(
        self,
        prompts: str | Sequence[str],
        sampling_params: SamplingParams,
        *,
        on_token: Callable[[int, int], None] | None = None,
    ) -> list[RequestOutput]:
        """Generate completions, optionally delivering (batch row, token ID).

        CUDA callbacks run on the calling thread after asynchronous readback;
        they may lag GPU generation. They include the terminating token, like
        the returned token_ids, but never include discarded overrun tokens.
        A slow callback delays submission; exceptions abort and close the session.
        """
        # The engine owns prompt normalization and request/session lifecycle.
        sampling_params.validate()
        return self.engine.generate(prompts, sampling_params, on_token=on_token)
