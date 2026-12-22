"""Bounded single-worker index pipeline; results are published by the caller."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter


class PrefillPipeline:
    def __init__(self, max_pending, publish):
        if type(max_pending) is not int or max_pending <= 0:
            raise ValueError("prefill max_pending must be positive")
        self.max_pending = max_pending
        self.publish = publish
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="imi-prefill")
        self._pending = deque()
        self._closed = False
        self._submitted = self._completed = self._peak = 0
        self._wait_seconds = self._worker_seconds = 0.0
        self._wait_by_reason = dict(backpressure=0.0, ready_collection=0.0, final_drain=0.0)
        self._submit_seconds = 0.0

    @staticmethod
    def _run(job):
        start = perf_counter()
        result = job()
        return result, perf_counter() - start

    def _collect(self, reason):
        layer, future = self._pending.popleft()
        start = perf_counter()
        try:
            result, elapsed = future.result()
            self.publish(layer, result)
            self._worker_seconds += elapsed
            self._completed += 1
        finally:
            elapsed = perf_counter() - start
            self._wait_seconds += elapsed
            self._wait_by_reason[reason] += elapsed

    def make_room(self):
        if self._closed:
            raise RuntimeError("prefill pipeline is closed")
        while self._pending and (len(self._pending) >= self.max_pending or self._pending[0][1].done()):
            self._collect("ready_collection" if self._pending[0][1].done() else "backpressure")

    def submit(self, layer, job):
        self.make_room()
        start = perf_counter()
        future = self._executor.submit(self._run, job)
        self._pending.append((layer, future))
        self._submit_seconds += perf_counter() - start
        self._submitted += 1
        self._peak = max(self._peak, len(self._pending))

    def close(self):
        if self._closed:
            return
        failure = None
        try:
            while self._pending:
                try:
                    self._collect("final_drain")
                except Exception as exc:
                    if failure is None:
                        failure = exc
                    else:
                        # Preserve later failures in the exception chain.
                        exc.__context__ = failure
                        failure = exc
        finally:
            self._executor.shutdown(wait=True)
            self._closed = True
            self.publish = None  # Break the request-cache callback ownership cycle.
        if failure is not None:
            raise failure

    def stats(self):
        return dict(submitted=self._submitted, completed=self._completed,
                    peak_pending=self._peak, main_wait_seconds=self._wait_seconds,
                    worker_seconds=self._worker_seconds,
                    main_wait_by_reason_seconds=dict(self._wait_by_reason),
                    submit_seconds=self._submit_seconds)
