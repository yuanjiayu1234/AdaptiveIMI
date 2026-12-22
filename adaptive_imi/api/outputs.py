"""Stable output objects returned by the public generation API."""

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class CompletionOutput:
    """One generated completion."""

    text: str
    token_ids: list[int]
    finish_reason: Optional[str] = None


@dataclass
class RequestOutput:
    """Generation result for one input prompt."""

    prompt: str
    prompt_token_ids: list[int]
    outputs: list[CompletionOutput]

    # Backend-specific measurements should remain optional so normal users do
    # not depend on profiling internals.
    metrics: dict[str, Any] = field(default_factory=dict)
