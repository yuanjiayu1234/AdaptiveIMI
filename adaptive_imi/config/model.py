"""Model-independent metadata required by the inference engine."""

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class ModelConfig:
    """Minimal decoder-only Transformer metadata.

    Model adapters may retain richer HuggingFace configuration separately, but
    the engine should depend only on this stable subset.
    """

    model_type: str
    num_layers: int
    hidden_size: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    vocab_size: int
    max_position_embeddings: Optional[int] = None
    rope_theta: Optional[float] = None
