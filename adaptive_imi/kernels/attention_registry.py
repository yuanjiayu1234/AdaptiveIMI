"""Named factories for validated attention kernel implementations."""

from typing import Callable

from .attention_ops import FlashAttentionOps
from .contracts import AttentionOps


class AttentionOpsRegistry:
    """Construct an attention implementation by its explicit kernel name."""

    def __init__(self) -> None:
        self._factories: dict[str, Callable[[], AttentionOps]] = {
            "fa2": FlashAttentionOps,
        }

    def register(self, name: str, factory: Callable[[], AttentionOps]) -> None:
        if not isinstance(name, str) or not name or name != name.strip():
            raise ValueError("attention kernel name must be a non-empty unspaced string")
        if not callable(factory):
            raise TypeError("attention kernel factory must be callable")
        if name in self._factories:
            raise ValueError(f"attention kernel {name!r} is already registered")
        self._factories[name] = factory

    def create(self, name: str) -> AttentionOps:
        try:
            factory = self._factories[name]
        except KeyError as exc:
            available = ", ".join(sorted(self._factories))
            raise ValueError(
                f"unknown attention kernel {name!r}; available: {available}"
            ) from exc
        return factory()

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._factories))
