"""Full-attention KV cache with transactional decode updates."""

from dataclasses import dataclass

import torch

from ..config.model import ModelConfig
from ..config.request import RequestContext


@dataclass(frozen=True)
class FullDecodeState:
    """Inputs for one FlashAttention KV-cache decode call.

    ``cache_seqlens`` is the length before the current K/V is written. The
    FlashAttention kernel writes the current K/V at that position. Lengths are
    committed only after the kernel returns successfully.
    """

    key_cache: torch.Tensor
    value_cache: torch.Tensor
    cache_seqlens: torch.Tensor


class FullKVCache:
    """Owns dense per-layer KV storage for FlashAttention."""

    def __init__(
        self,
        model_config: ModelConfig,
        request: RequestContext,
        *,
        dtype: torch.dtype | None = None,
    ) -> None:
        request.validate()
        self.model_config = model_config
        self.request = request
        self.dtype = dtype
        self._keys: list[torch.Tensor | None] = [None] * model_config.num_layers
        self._values: list[torch.Tensor | None] = [None] * model_config.num_layers
        self._layer_lengths = [
            torch.tensor(request.input_lengths, dtype=torch.int32, device=request.device)
            for _ in range(model_config.num_layers)
        ]
        self._decoded_tokens = [0] * model_config.num_layers
        self._prefill_started = False
        self._decode_prepared = False
        self._closed = False
        self._chunk_ends = [0] * model_config.num_layers

    @property
    def lengths(self) -> torch.Tensor:
        self._ensure_open()
        return self.lengths_for_layer(0)

    def lengths_for_layer(self, layer_idx: int) -> torch.Tensor:
        self._ensure_open()
        self._validate_layer(layer_idx)
        return self._layer_lengths[layer_idx]

    def begin_prefill(self, *, input_lengths: list[int]) -> None:
        self._ensure_open()
        if self._prefill_started:
            raise RuntimeError("full KV cache prefill has already started")
        if len(input_lengths) != self.request.batch_size:
            raise ValueError("input_lengths must match request batch size")
        if tuple(int(x) for x in input_lengths) != self.request.input_lengths:
            raise ValueError("prefill input_lengths differ from request metadata")
        if len(set(int(x) for x in input_lengths)) != 1:
            raise ValueError(
                "FullAttention prefill currently requires equal prompt lengths; "
                "ragged prefill needs a cu_seqlens-aware model/backend contract"
            )
        self._prefill_started = True

    def store_prefill(
        self,
        *,
        layer_idx: int,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> None:
        self._ensure_open()
        self._validate_layer(layer_idx)
        self._validate_kv(key, value)
        if not self._prefill_started:
            self.begin_prefill(input_lengths=list(self.request.input_lengths))
        seq_len = int(key.shape[1])
        if seq_len > self.request.max_model_len:
            raise ValueError("prefill sequence length exceeds max_model_len")
        if any(int(length) != seq_len for length in self.request.input_lengths):
            raise ValueError(
                "prefill K/V sequence length must match every request input length"
            )
        self._ensure_layer_storage(layer_idx, key)
        self._keys[layer_idx][:, :seq_len].copy_(key)
        self._values[layer_idx][:, :seq_len].copy_(value)

    def append_prefill_chunk(self, *, layer_idx, key, value, start, end, total):
        self._ensure_open()
        self._validate_layer(layer_idx)
        self._validate_kv(key, value)
        if total != self.request.input_lengths[0]:
            raise ValueError("chunk prompt geometry differs from request")
        if start != self._chunk_ends[layer_idx] or end-start != key.shape[1] or not start < end <= total:
            raise ValueError("prefill chunks must cover prompt in order")
        if not self._prefill_started:
            self.begin_prefill(input_lengths=list(self.request.input_lengths))
        self._ensure_layer_storage(layer_idx, key)
        self._keys[layer_idx][:, start:end].copy_(key)
        self._values[layer_idx][:, start:end].copy_(value)
        self._chunk_ends[layer_idx] = end
        return self._keys[layer_idx][:, :end], self._values[layer_idx][:, :end]

    def prepare_decode(self) -> None:
        self._ensure_open()
        if not self._prefill_started:
            raise RuntimeError("cannot prepare decode before prefill")
        self._decode_prepared = True

    def begin_decode(
        self,
        *,
        layer_idx: int,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> FullDecodeState:
        self._ensure_open()
        if not self._decode_prepared:
            raise RuntimeError("cannot decode before prepare_decode")
        self._validate_layer(layer_idx)
        self._validate_kv(key, value)
        if key.shape[1] != 1:
            raise ValueError("FullKVCache decode expects one current token")
        self._ensure_layer_storage(layer_idx, key)
        if self.request.input_lengths[0] + self._decoded_tokens[layer_idx] >= self.request.max_model_len:
            raise RuntimeError("decode would exceed max_model_len")
        return FullDecodeState(
            key_cache=self._keys[layer_idx],
            value_cache=self._values[layer_idx],
            cache_seqlens=self._layer_lengths[layer_idx],
        )

    def commit_decode(self, *, layer_idx: int) -> None:
        self._ensure_open()
        self._validate_layer(layer_idx)
        self._layer_lengths[layer_idx].add_(1)
        self._decoded_tokens[layer_idx] += 1

    def close(self) -> None:
        self._keys.clear()
        self._values.clear()
        self._layer_lengths.clear()
        self._decoded_tokens.clear()
        self._closed = True

    def _ensure_layer_storage(self, layer_idx: int, key: torch.Tensor) -> None:
        expected = (
            self.request.batch_size,
            self.request.max_model_len,
            self.model_config.num_key_value_heads,
            self.model_config.head_dim,
        )
        if self._keys[layer_idx] is None:
            dtype = self.dtype or key.dtype
            self._keys[layer_idx] = torch.empty(expected, dtype=dtype, device=key.device)
            self._values[layer_idx] = torch.empty_like(self._keys[layer_idx])
        if tuple(self._keys[layer_idx].shape) != expected:
            raise RuntimeError("full KV cache layer storage shape is inconsistent")

    def _validate_kv(self, key: torch.Tensor, value: torch.Tensor) -> None:
        if key.shape != value.shape:
            raise ValueError("key and value shapes must match")
        expected_prefix = (
            self.request.batch_size,
            self.model_config.num_key_value_heads,
        )
        if key.ndim != 4 or (key.shape[0], key.shape[2]) != expected_prefix:
            raise ValueError(
                "FullKVCache expects K/V shape "
                f"[{self.request.batch_size}, tokens, {self.model_config.num_key_value_heads}, head_dim]"
            )
        if key.shape[3] != self.model_config.head_dim:
            raise ValueError("K/V head_dim does not match ModelConfig")
        if key.device.type == "cpu" and str(self.request.device).startswith("cuda"):
            raise RuntimeError("FullKVCache received CPU K/V for a CUDA request")

    def _validate_layer(self, layer_idx: int) -> None:
        if not 0 <= int(layer_idx) < self.model_config.num_layers:
            raise IndexError(f"layer_idx out of range: {layer_idx}")

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("full KV cache is closed")
