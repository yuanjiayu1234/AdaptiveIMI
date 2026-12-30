"""Offline data parallelism with exact-length microbatches."""

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import os

from .llm import LLM
from ..plugins import load_plugins


def _init(device, factory, options, plugins):
    global _replica
    os.environ["CUDA_VISIBLE_DEVICES"] = device
    load_plugins(*plugins)
    _replica = factory(device="cuda:0", **options)


def _encode(prompts):
    if not _replica.engine.supports_row_encoding:
        return None
    return _replica.engine.model.encode_rows(prompts)


def _generate(prompts, params, rows=None):
    if rows is None:
        outputs = _replica.generate(prompts, params)
    else:
        outputs = _replica.engine.generate_rows(prompts, rows, params)
    if len(outputs) != len(prompts) or any(o.prompt != p for o, p in zip(outputs, prompts)):
        raise RuntimeError("replica returned missing or reordered requests")
    return outputs


def _batches(count, width, capacity):
    # Balance the last wave too, without padding or duplicating requests.
    for start in range(0, count, width * capacity):
        base, extra = divmod(min(count - start, width * capacity), width)
        for rank in range(width):
            size = base + (rank < extra)
            if size:
                yield rank, slice(start, start + size)
                start += size


def _schedule(lengths, width, capacity, max_tokens):
    """Pack equal lengths, then dispatch larger token workloads first."""
    groups = {}
    for i, length in enumerate(lengths):
        groups.setdefault(length, []).append(i)
    if len(groups) <= 1:
        for rank, part in _batches(len(lengths), width, capacity):
            yield rank, list(range(part.start, part.stop))
        return
    batches = [indices[i:i+capacity] for indices in groups.values()
               for i in range(0, len(indices), capacity)]

    def cost(indices):
        return (lengths[indices[0]] + max_tokens) * len(indices)

    # Use otherwise idle devices when there are too few buckets.
    while len(batches) < min(width, len(lengths)):
        largest = max((b for b in batches if len(b) > 1), key=cost)
        split = (len(largest) + 1) // 2
        batches.append(largest[split:])
        del largest[split:]
    loads = [0] * width
    for indices in sorted(batches, key=cost, reverse=True):
        rank = min(range(width), key=loads.__getitem__)
        loads[rank] += cost(indices)
        yield rank, indices


def _joint_schedule(lengths, width, capacity):
    """Balance each wave by pairing long and short rows across replicas."""
    if len(set(lengths)) <= 1:
        for rank, part in _batches(len(lengths), width, capacity):
            yield rank, list(range(part.start, part.stop))
        return
    indices = sorted(range(len(lengths)), key=lengths.__getitem__, reverse=True)
    for start in range(0, len(indices), width * capacity):
        wave = indices[start:start + width * capacity]
        groups = [[] for _ in range(width)]
        for i, index in enumerate(wave):
            row, col = divmod(i, width)
            groups[col if row % 2 == 0 else width - col - 1].append(index)
        for rank, group in enumerate(groups):
            if group:
                yield rank, group


class DataParallelLLM:
    """One persistent spawned LLM per visible GPU. Use as a context manager.

    GPU indices are relative to the parent's CUDA_VISIBLE_DEVICES. Pass only
    serializable constructor options. A custom factory must be importable and
    must construct its model inside the worker. No streaming or padding.
    """

    def __init__(self, *, devices, batch_size, factory=LLM, **options):
        devices = tuple(devices)
        if not devices or any(type(i) is not int or i < 0 for i in devices):
            raise ValueError("expected nonnegative GPU indices")
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("invalid per-device batch_size")
        if "device" in options:
            raise ValueError("use devices instead of device")
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        if visible is None:
            labels = list(map(str, devices))
        else:
            ids = [s.strip() for s in visible.split(",")]
            if max(devices) >= len(ids) or any(not s or s == "-1" for s in ids):
                raise ValueError("invalid visible GPU selection")
            labels = [ids[i] for i in devices]
        if len(set(labels)) != len(labels):
            raise ValueError("duplicate GPU")
        self._standard = factory is LLM
        self._joint = self._standard and options.get('joint_decode', False)
        self.batch_size = batch_size
        plugins = load_plugins()
        self._workers = [
            ProcessPoolExecutor(1, mp_context=get_context("spawn"), initializer=_init,
                                initargs=(label, factory, options, plugins))
            for label in labels
        ]

    def generate(self, prompts, sampling_params, *, replicas=None):
        """Use the first replicas workers, preserving input order across waves."""
        width = len(self._workers) if replicas is None else replicas
        if type(width) is not int or not 1 <= width <= len(self._workers):
            raise ValueError("invalid replica count or closed pool")
        sampling_params.validate()
        prompts = [prompts] if isinstance(prompts, str) else list(prompts)
        rows = None
        if self._standard and len(prompts) > 1 and self.batch_size > 1:
            if any(not isinstance(p, str) for p in prompts):
                raise ValueError("expected text prompts")
            # Tokenize once in parallel using the workers' own tokenizers.
            parts = [self._workers[i].submit(_encode, prompts[part])
                     for i, part in _batches(len(prompts), width, len(prompts))]
            encoded = [part.result() for part in parts]
            if all(part is not None for part in encoded):
                rows = [row for part in encoded for row in part]
                if len(rows) != len(prompts) or any(not row for row in rows):
                    raise ValueError("expected one nonempty token row per prompt")
        return self._dispatch(prompts, sampling_params, rows, width)

    def generate_rows(self, prompts, rows, sampling_params):
        """Dispatch pre-tokenized inputs without reapplying templates or adding padding."""
        sampling_params.validate()
        if not self._workers:
            raise ValueError("closed pool")
        if not prompts or len(prompts) != len(rows) or any(not row for row in rows):
            raise ValueError("expected one nonempty token row per prompt")
        return self._dispatch(prompts, sampling_params, rows, len(self._workers))

    def _dispatch(self, prompts, sampling_params, rows, width):
        lengths = list(map(len, rows)) if rows is not None else [1] * len(prompts)
        jobs = []
        results = [None] * len(prompts)
        try:
            schedule = (_joint_schedule(lengths, width, self.batch_size) if self._joint
                        else _schedule(lengths, width, self.batch_size, sampling_params.max_tokens))
            for rank, indices in schedule:
                tokens = [rows[i] for i in indices] if rows is not None else None
                future = self._workers[rank].submit(
                    _generate, [prompts[i] for i in indices], sampling_params, tokens)
                jobs.append((indices, future))
            for indices, future in jobs:
                for index, output in zip(indices, future.result(), strict=True):
                    results[index] = output
            return results
        except BaseException:
            for _, job in jobs:
                job.cancel()
            raise

    def close(self):
        for worker in self._workers:
            worker.shutdown(wait=True, cancel_futures=True)
        self._workers.clear()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
