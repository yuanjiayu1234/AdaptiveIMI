"""Sampling configuration exposed to users."""

from dataclasses import dataclass
from typing import Optional


@dataclass
class SamplingParams:
    """Controls autoregressive token sampling.

    This class should remain model-independent. Tokenizer-specific stop token
    handling belongs to the engine/model integration layer.
    """

    max_tokens: int = 16
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = -1
    ignore_eos: bool = False
    stop: Optional[list[str]] = None

    def validate(self) -> None:
        """Validate public values before a request enters the engine."""
        if self.max_tokens <= 0:
            raise ValueError("max_tokens must be positive")
        if self.temperature < 0:
            raise ValueError("temperature must be non-negative")
        if not 0 < self.top_p <= 1:
            raise ValueError("top_p must be in (0, 1]")
        if self.top_k == 0 or self.top_k < -1:
            raise ValueError("top_k must be -1 or a positive integer")
        if self.stop is not None and any(not isinstance(value, str) for value in self.stop):
            raise TypeError("stop must contain only strings")
        if isinstance(self.stop, str) or (self.stop and any(not value for value in self.stop)):
            raise ValueError("stop must be a list of non-empty strings")
