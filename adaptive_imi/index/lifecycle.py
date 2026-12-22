"""Prompt coverage and one-shot submission, independent of payload layout."""
from dataclasses import dataclass
from enum import Enum


@dataclass(frozen=True)
class RequestKey:
    request_id: str
    generation: int = 0

    def __post_init__(self):
        if not self.request_id or self.generation < 0:
            raise ValueError("request identity requires a name and non-negative generation")


class PromptLayerPhase(Enum):
    COLLECTING = "collecting"
    SEALED = "sealed"
    SUBMITTED = "submitted"
    READY = "ready"
    FAILED = "failed"


class PromptLayerLifecycle:
    """Control-plane metadata only: append never clusters or copies tensors."""
    def __init__(self, expected_tokens: int):
        if type(expected_tokens) is not int or expected_tokens <= 0:
            raise ValueError("expected_tokens must be positive")
        self.expected_tokens = expected_tokens
        self.received_tokens = 0
        self.phase = PromptLayerPhase.COLLECTING

    def append(self, start: int, end: int):
        if self.phase is not PromptLayerPhase.COLLECTING:
            raise RuntimeError("cannot append after layer seal")
        if start != self.received_tokens or not start < end <= self.expected_tokens:
            raise ValueError("prompt chunks must be contiguous, non-overlapping and in range")
        self.received_tokens = end

    def seal(self):
        if self.phase is not PromptLayerPhase.COLLECTING:
            raise RuntimeError("prompt layer already sealed")
        if self.received_tokens != self.expected_tokens:
            raise RuntimeError("cannot seal incomplete prompt layer")
        self.phase = PromptLayerPhase.SEALED

    def submit(self):
        if self.phase is not PromptLayerPhase.SEALED:
            raise RuntimeError("index submission requires a sealed, unsubmitted layer")
        self.phase = PromptLayerPhase.SUBMITTED

    def publish(self):
        if self.phase is not PromptLayerPhase.SUBMITTED:
            raise RuntimeError("index publication requires a submitted layer")
        self.phase = PromptLayerPhase.READY

    def fail(self):
        if self.phase is PromptLayerPhase.READY:
            raise RuntimeError("cannot fail an already published layer")
        self.phase = PromptLayerPhase.FAILED
