"""Explicit model/payload boundary; reserved kinds are not implementations."""
from dataclasses import dataclass
from enum import Enum


class PayloadKind(Enum):
    EXPLICIT_KV = 'explicit_kv'
    MLA_LATENT = 'mla_latent'


@dataclass(frozen=True)
class PayloadSpec:
    kind: PayloadKind
    kv_heads: int
    key_dim: int
    value_dim: int
    layout: str = 'BTHD'

    def require_explicit_kv(self):
        if self.kind is not PayloadKind.EXPLICIT_KV:
            raise NotImplementedError('MLA payload is reserved; no MLA backend is implemented')
        if min(self.kv_heads, self.key_dim, self.value_dim) <= 0:
            raise ValueError('payload dimensions must be positive')
        if self.layout != 'BTHD' or self.key_dim != self.value_dim:
            raise NotImplementedError('current backend requires BTHD KV with equal key/value dimensions')


@dataclass(frozen=True)
class ModelCapabilities:
    payload: PayloadSpec
    chunked_prefill: bool = False
    ragged_batch: bool = False
    dynamic_batch: bool = False
    # The one-token layer forward has no host-side control flow that depends on
    # tensor values, so a whole decode step can be captured as one CUDA Graph.
    graph_decode: bool = False

    @classmethod
    def from_legacy_config(cls, config):
        return cls(PayloadSpec(PayloadKind.EXPLICIT_KV, config.num_key_value_heads,
                               config.head_dim, config.head_dim))
