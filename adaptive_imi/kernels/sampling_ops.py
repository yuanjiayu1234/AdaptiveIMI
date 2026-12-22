"""FlashInfer sampling adapter."""

import torch

from .capabilities import KernelCapabilities


class FlashInferSamplingOps:
    """Wraps FlashInfer top-k/top-p sampling."""

    def __init__(self) -> None:
        try:
            import flashinfer
        except Exception as exc:
            raise RuntimeError(
                "FlashInferSamplingOps requires flashinfer; "
                "no slow Python fallback is available."
            ) from exc
        self._flashinfer = flashinfer
        self.capabilities = KernelCapabilities(name="flashinfer-sampling")

    def sample(
        self,
        logits: torch.Tensor,
        *,
        temperature: float,
        top_p: float,
        top_k: int,
        seed: torch.Tensor | None = None,
        offset: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if not logits.is_cuda:
            raise RuntimeError("FlashInfer sampling requires CUDA logits")
        if logits.ndim != 3 or logits.shape[1] != 1:
            raise ValueError("sampling logits must have shape [batch, 1, vocab]")
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        if not 0 < top_p <= 1 or top_k == 0 or top_k < -1:
            raise ValueError("invalid top_k/top_p")
        top_k = logits.shape[-1] if top_k == -1 else min(top_k, logits.shape[-1])
        logits_2d = logits.squeeze(1)
        if temperature != 1.0:
            logits_2d = logits_2d / temperature
        # ``seed`` and ``offset`` are one-element int64 device tensors read by the
        # kernel, so a captured decode step draws new samples on every replay; the
        # caller advances them. FlashInfer silently falls back to the host
        # generator, whose values a capture would freeze, unless both are given.
        if (seed is None) != (offset is None):
            raise ValueError("seed and offset must be given together")
        # The exact FlashInfer sampling signature is version-dependent. Keep
        # this adapter as the single compatibility point and fail loudly when
        # the installed version does not match the supported contract.
        try:
            return self._flashinfer.sampling.top_k_top_p_sampling_from_logits(
                logits_2d,
                top_k=top_k,
                top_p=top_p,
                seed=seed,
                offset=offset,
            )
        except Exception as exc:
            raise RuntimeError("FlashInfer sampling invocation failed") from exc
