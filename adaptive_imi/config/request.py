"""Request/session metadata shared across engine and attention backends."""

from dataclasses import dataclass


@dataclass(frozen=True)
class RequestContext:
    """Immutable shape and placement metadata for one generation session.

    Lengths are recorded per sequence. Current dense and AdaptiveIMI
    prefill backends require equal lengths within a static batch.
    """

    batch_size: int
    input_lengths: tuple[int, ...]
    max_model_len: int
    max_new_tokens: int
    device: str

    def validate(self) -> None:
        """Validate request shape before allocating backend state."""
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if len(self.input_lengths) != self.batch_size:
            raise ValueError(
                "input_lengths must contain one length per batch item: "
                f"got {len(self.input_lengths)} for batch_size={self.batch_size}"
            )
        if any(int(length) <= 0 for length in self.input_lengths):
            raise ValueError("all input_lengths must be positive")
        if self.max_model_len <= 0:
            raise ValueError("max_model_len must be positive")
        if self.max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be positive")
        if any(int(length) + self.max_new_tokens > self.max_model_len for length in self.input_lengths):
            raise ValueError(
                "input length plus max_new_tokens exceeds max_model_len: "
                f"input_lengths={self.input_lengths}, max_new_tokens={self.max_new_tokens}, "
                f"max_model_len={self.max_model_len}"
            )
