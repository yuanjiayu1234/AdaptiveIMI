"""Own complete-layer inputs without coupling collection to index construction."""
from dataclasses import dataclass
import torch
from .lifecycle import PromptLayerLifecycle


@dataclass(frozen=True)
class SealedPromptLayer:
    layer_idx: int
    key: torch.Tensor
    value: torch.Tensor


class PromptLayerStore:
    """Ordered BTHD collection; no clustering or CPU reorder occurs here.

    Full-layer input is retained without a copy. Partial chunks use an explicit
    full-layer workspace. Callers must not mutate submitted source tensors.
    """
    def __init__(self, layer_idx, expected_tokens):
        self.layer_idx = layer_idx
        self.lifecycle = PromptLayerLifecycle(expected_tokens)
        self.key = self.value = None
        self._ready = None

    def append(self, start, end, key, value):
        if key.ndim != 4 or key.shape != value.shape or end-start != key.shape[1]:
            raise ValueError('chunk must contain matching BTHD KV for its token range')
        if key.dtype != value.dtype or key.device != value.device:
            raise ValueError('chunk K/V dtype and device must match')
        if self.key is not None:
            if (key.shape[0], key.shape[2:]) != (self.key.shape[0], self.key.shape[2:]) or key.dtype != self.key.dtype or key.device != self.key.device:
                raise ValueError('chunk geometry changed within layer')
        # Validate coverage before allocation, but commit only after a valid copy.
        phase = self.lifecycle.phase
        from .lifecycle import PromptLayerPhase
        if phase is not PromptLayerPhase.COLLECTING:
            raise RuntimeError('cannot append after layer seal')
        if start != self.lifecycle.received_tokens or not start < end <= self.lifecycle.expected_tokens:
            raise ValueError('prompt chunks must be contiguous, non-overlapping and in range')
        if self._ready is not None:
            torch.cuda.current_stream(key.device).wait_event(self._ready)
        if start == 0 and end == self.lifecycle.expected_tokens:
            self.key, self.value = key, value
        else:
            if self.key is None:
                shape = (key.shape[0], self.lifecycle.expected_tokens, key.shape[2], key.shape[3])
                self.key = torch.empty(shape, device=key.device, dtype=key.dtype)
                self.value = torch.empty_like(self.key)
            if key.is_cuda:
                self.key.record_stream(torch.cuda.current_stream(key.device))
                self.value.record_stream(torch.cuda.current_stream(key.device))
            self.key[:, start:end].copy_(key)
            self.value[:, start:end].copy_(value)
        if key.is_cuda:
            self._ready = torch.cuda.Event()
            self._ready.record(torch.cuda.current_stream(key.device))
        self.lifecycle.append(start, end)

    def seal(self):
        self.lifecycle.seal()
        if self._ready is not None:
            torch.cuda.current_stream(self.key.device).wait_event(self._ready)
        return SealedPromptLayer(self.layer_idx, self.key, self.value)

    def release_inputs(self):
        # Submitted task retains its own references and must protect stream use.
        self.key = self.value = self._ready = None
