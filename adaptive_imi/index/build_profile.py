"""Opt-in prefill build timing that adds no synchronization."""
from contextvars import ContextVar
from time import perf_counter
import torch

active_pipeline_profile = ContextVar("active_pipeline_profile", default=None)


class PipelineBuildProfile:
    """Host intervals and stream-local CUDA spans; resolve after existing joins."""
    def __init__(self):
        self.rows = []
        self.previous = None
        self.spans = []

    def start(self):
        self.previous = perf_counter()

    def mark(self, stage):
        now = perf_counter()
        self.rows.append({"stage": stage, "wall_ms": (now - self.previous) * 1000})
        self.previous = now

    def gpu_span(self, name):
        from contextlib import contextmanager

        @contextmanager
        def span():
            stream = torch.cuda.current_stream()
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record(stream)
            try:
                yield
            finally:
                end.record(stream)
                self.spans.append((name, start, end))
        return span()

    def report(self):
        # Caller has already joined the build stream and raw copy stream.
        return dict(host_stages=self.rows,
                    cuda_spans_ms={name: start.elapsed_time(end) for name, start, end in self.spans})
