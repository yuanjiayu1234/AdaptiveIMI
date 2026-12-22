"""Request-owned raw KV staging, reused by sequential layer builds."""
from contextlib import contextmanager
from threading import Lock

import torch


class RawKVStaging:
    def __init__(self):
        self.keys = None
        self.values = None
        self.stream = None
        self.token_ids = None
        self.raw_chunks_end = 0
        self._lock = Lock()
        self._closed = False

    @contextmanager
    def lease(self):
        # The lease includes CPU reorder, not just completion of D2H.
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("raw KV staging is already in use")
        try:
            if self._closed:
                raise RuntimeError("raw KV staging is closed")
            yield self
        finally:
            self._lock.release()

    def prepare(self, source):
        """Called under a lease; request geometry must remain unchanged."""
        if self.keys is not None:
            if (self.keys.shape != source.shape or self.keys.dtype != source.dtype
                    or self.stream.device != source.device):
                raise ValueError("raw KV staging shape, dtype or device changed within request")
            return
        keys = torch.empty(source.shape, dtype=source.dtype, device="cpu", pin_memory=True)
        values = torch.empty_like(keys, pin_memory=True)
        stream = torch.cuda.Stream(device=source.device)
        self.keys, self.values, self.stream = keys, values, stream

    def begin_raw_chunks(self, source):
        """Caller exclusively owns this slot until the final build releases it."""
        self.prepare(source)
        self.raw_chunks_end = 0

    def append_raw_chunk(self, key, value, destination_start):
        if destination_start != self.raw_chunks_end:
            raise ValueError("raw KV chunks must cover the indexed region in order")
        end = destination_start + key.shape[1]
        if key.shape != value.shape or end > self.keys.shape[1]:
            raise ValueError("raw KV chunk exceeds staging capacity")
        self.stream.wait_stream(torch.cuda.current_stream(key.device))
        key.record_stream(self.stream)
        value.record_stream(self.stream)
        with torch.cuda.stream(self.stream):
            # A partial [B,T,H,D] destination has gaps between rows for B>1.
            # Copy contiguous rows directly into pinned storage. A strided
            # D2H copy can stage through a temporary and scatter on the CPU.
            if key.shape[0] == 1:
                self.keys[:, destination_start:end].copy_(key, non_blocking=True)
                self.values[:, destination_start:end].copy_(value, non_blocking=True)
            else:
                for row in range(key.shape[0]):
                    self.keys[row, destination_start:end].copy_(key[row], non_blocking=True)
                    self.values[row, destination_start:end].copy_(value[row], non_blocking=True)
        self.raw_chunks_end = end

    def prepare_token_ids(self, token_ids):
        if self.token_ids is None:
            self.token_ids = torch.empty(token_ids.shape, dtype=token_ids.dtype,
                                         device="cpu", pin_memory=True)
        elif self.token_ids.shape != token_ids.shape or self.token_ids.dtype != token_ids.dtype:
            raise ValueError("raw staging token ID geometry changed within request")

    def close(self):
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("cannot close raw KV staging during a build")
        try:
            if self.stream is not None:
                self.stream.synchronize()
            self.keys = self.values = self.stream = self.token_ids = None
            self._closed = True
        finally:
            self._lock.release()
