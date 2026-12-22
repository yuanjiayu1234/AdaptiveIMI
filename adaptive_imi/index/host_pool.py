"""Runtime-owned pinned output storage; requests own exclusive leases."""
from math import prod
from threading import Lock

import torch


class PinnedOutputPool:
    """Pinned host blocks for reordered prompt K/V, reused across requests.

    The pool sizes itself. A block serves any request that fits inside it, and
    a request that no idle block can serve replaces all of them, so the pool
    settles at the largest request seen rather than keeping one generation of
    blocks per prompt length. ``limit_bytes`` optionally caps what the pool may
    own; a request that cannot fit under it fails before anything is pinned.
    """

    def __init__(self, limit_bytes: int | None = None):
        if limit_bytes is not None and (type(limit_bytes) is not int or limit_bytes <= 0):
            raise ValueError("host pool limit must be a positive integer")
        self.limit_bytes = limit_bytes
        self._free = []
        self._active = {}
        self._owned_bytes = 0
        self._next_id = 0
        self._allocations = self._reuses = self._evictions = 0
        self._lock = Lock()

    def acquire(self, shape, dtype, device):
        shape = tuple(shape)
        device = torch.device(device)
        if device.type != "cuda" or device.index is None:
            raise ValueError("pinned output pool requires an explicit CUDA device")
        if len(shape) != 4 or any(n <= 0 for n in shape):
            raise ValueError("pinned output shape must be positive BHSD")
        count = prod(shape)
        size = 2 * count * torch.empty((), dtype=dtype).element_size()
        kind = (dtype, device)
        with self._lock:
            fits = [i for i, block in enumerate(self._free) if block[0] == kind and block[1] >= count]
            if fits:
                block = self._free.pop(min(fits, key=lambda i: self._free[i][1]))
                self._reuses += 1
            else:
                active_bytes = sum(block[2] for block in self._active.values())
                if self.limit_bytes is not None and active_bytes + size > self.limit_bytes:
                    raise MemoryError(
                        f"pinned output pool exhausted: active={active_bytes}, "
                        f"requested={size}, limit={self.limit_bytes} bytes"
                    )
                self._evictions += len(self._free)
                self._free.clear()
                self._owned_bytes = active_bytes
                # Allocate under the lock so simultaneous requests cannot exceed the limit.
                with torch.cuda.device(device):
                    keys = torch.empty((count,), dtype=dtype, device="cpu", pin_memory=True)
                    values = torch.empty_like(keys, pin_memory=True)
                block = (kind, count, size, keys, values)
                self._owned_bytes += size
                self._allocations += 1
            lease = self._next_id
            self._next_id += 1
            self._active[lease] = block
            return lease, block[3][:count].view(shape), block[4][:count].view(shape)

    def release(self, lease):
        """Caller must complete all CPU/GPU access before returning this lease."""
        with self._lock:
            if lease not in self._active:
                raise RuntimeError("unknown or already released pinned output lease")
            self._free.append(self._active.pop(lease))

    def clear(self):
        """Drop idle blocks; active requests remain valid. Allocator may cache pages."""
        with self._lock:
            released = sum(block[2] for block in self._free)
            self._free.clear()
            self._owned_bytes -= released
            return released

    def stats(self):
        with self._lock:
            active = sum(block[2] for block in self._active.values())
            return dict(limit_bytes=self.limit_bytes, owned_bytes=self._owned_bytes,
                        active_bytes=active, free_bytes=self._owned_bytes-active,
                        allocations=self._allocations, reuses=self._reuses,
                        evictions=self._evictions, active_leases=len(self._active))


class RequestOutputLeases:
    """Owned by one cache, including partially completed/failed index builds."""
    def __init__(self, pool, device):
        self.pool = pool
        self.device = device
        self._leases = []
        self._closed = False

    def allocate(self, shape, dtype, device):
        if self._closed:
            raise RuntimeError("request output leases are closed")
        actual_device = torch.device(device)
        expected_device = torch.device(self.device)
        if (actual_device.type != expected_device.type or
                (expected_device.index is not None and actual_device != expected_device)):
            raise ValueError("output lease device differs from request device")
        lease, keys, values = self.pool.acquire(shape, dtype, actual_device)
        self.device = str(actual_device)
        self._leases.append(lease)
        return keys, values

    def close(self):
        if self._closed:
            return
        if self._leases:
            # UVA gathers may read pinned output on graph or promotion streams.
            # If synchronization fails, retain leases rather than reuse unsafe memory.
            torch.cuda.synchronize(self.device)
            for lease in self._leases:
                self.pool.release(lease)
            self._leases.clear()
        self._closed = True
