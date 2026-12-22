"""Canonical KV layout declarations used by the new index path."""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class PrefillLayout:
    """Describes model-facing BTHD KV and its indexed middle region.

    The public model layout remains ``[batch, tokens, kv_heads, head_dim]``.
    The builder adapter may create BHTD/BTHD views internally. Ragged prompt
    support is represented by ``token_counts`` but is rejected by the first
    builder until its masking/layout contract is finalized.
    """

    batch_size: int
    sequence_length: int
    kv_heads: int
    head_dim: int
    static_prefix_tokens: int
    static_suffix_tokens: int
    token_counts: torch.Tensor

    @property
    def middle_start(self) -> int:
        return self.static_prefix_tokens

    @property
    def middle_length(self) -> int:
        return self.sequence_length - self.static_prefix_tokens - self.static_suffix_tokens

    def validate(self) -> None:
        if self.batch_size <= 0 or self.sequence_length <= 0:
            raise ValueError("prefill layout batch_size and sequence_length must be positive")
        if self.kv_heads <= 0 or self.head_dim <= 0:
            raise ValueError("prefill layout kv_heads and head_dim must be positive")
        if self.static_prefix_tokens < 0 or self.static_suffix_tokens < 0:
            raise ValueError("static prefix/suffix lengths must be non-negative")
        if self.middle_length <= 0:
            raise ValueError("AdaptiveIMI indexed middle region must be non-empty")
        counts = self.token_counts.detach().to(device="cpu", dtype=torch.int32).view(-1)
        if counts.numel() != self.batch_size:
            raise ValueError("token_counts must contain one value per batch item")
        if bool((counts <= 0).any().item()) or bool((counts > self.sequence_length).any().item()):
            raise ValueError("token_counts must be within [1, sequence_length]")
        if bool((counts != self.sequence_length).any().item()):
            raise ValueError(
                "the first GPU builder requires equal-length prefill; "
                "ragged layout support remains an explicit future extension"
            )

    @classmethod
    def from_kv(
        cls,
        key: torch.Tensor,
        *,
        static_prefix_tokens: int,
        static_suffix_tokens: int,
        token_counts: torch.Tensor | list[int],
    ) -> "PrefillLayout":
        if key.ndim != 4:
            raise ValueError("model KV must use [batch, tokens, kv_heads, head_dim]")
        layout = cls(
            batch_size=int(key.shape[0]),
            sequence_length=int(key.shape[1]),
            kv_heads=int(key.shape[2]),
            head_dim=int(key.shape[3]),
            static_prefix_tokens=int(static_prefix_tokens),
            static_suffix_tokens=int(static_suffix_tokens),
            token_counts=torch.as_tensor(token_counts, dtype=torch.int32, device="cpu"),
        )
        layout.validate()
        return layout
