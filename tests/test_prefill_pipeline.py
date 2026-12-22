"""Bounded background build scheduling and cleanup, without timing assertions."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Event

import pytest
import torch

from adaptive_imi.cache.prefill_pipeline import PrefillPipeline
from adaptive_imi.cache.adaptive_imi import AdaptiveIMIKVCache
from adaptive_imi.config.adaptive_imi import AdaptiveIMIConfig
from adaptive_imi.index.host_pool import PinnedOutputPool
from adaptive_imi.index.partition_cache import PartitionTensorCache
from tests.fakes import FakeIndexTicket
from tests.test_adaptive_prefill import AdaptivePrefillTests, _FakeIndexBuilder


def test_submit_returns_before_reorder_and_backpressure_waits():
    started, release, attempting = Event(), Event(), Event()
    outputs = []
    pipeline = PrefillPipeline(1, lambda layer, value: outputs.append((layer, value)))
    def blocked():
        started.set()
        assert release.wait(5)
        return 7
    pipeline.submit(0, blocked)
    assert started.wait(5)
    assert outputs == []
    def next_layer():
        attempting.set()
        pipeline.submit(1, lambda: 8)
    with ThreadPoolExecutor(1) as main:
        future = main.submit(next_layer)
        try:
            assert attempting.wait(5)
            assert not future.done()
        finally:
            release.set()
        future.result(timeout=5)
    pipeline.close()
    pipeline.close()
    assert outputs == [(0, 7), (1, 8)]
    assert pipeline.stats()['peak_pending'] == 1
    assert sum(pipeline.stats()['main_wait_by_reason_seconds'].values()) == pytest.approx(pipeline.stats()['main_wait_seconds'])
    with pytest.raises(RuntimeError, match='closed'):
        pipeline.submit(2, lambda: 9)


def test_worker_failure_drains_remaining_jobs():
    release, second_finished = Event(), Event()
    pipeline = PrefillPipeline(2, lambda *_: None)
    def fail():
        assert release.wait(5)
        raise ValueError('reorder failure')
    pipeline.submit(0, fail)
    pipeline.submit(1, lambda: second_finished.set())
    release.set()
    with pytest.raises(ValueError, match='reorder failure'):
        pipeline.close()
    assert second_finished.is_set()
    pipeline.close()


def cache_for(builder, device='cpu', layers=2, host_pool=None, prefill_timing=False, batch=1):
    return AdaptiveIMIKVCache(
        replace(AdaptivePrefillTests.model_config, num_layers=layers),
        AdaptiveIMIConfig(static_prefix_tokens=1, static_suffix_tokens=1, prefill_max_pending=2),
        batch_size=batch, input_lengths=[66]*batch, max_model_len=70, max_new_tokens=2,
        device=device, index_builder=builder, host_pool=host_pool or PinnedOutputPool(),
        partition_cache=PartitionTensorCache(), prefill_timing=prefill_timing,
    )


def test_cache_publishes_at_finalize_and_inference_mode_is_propagated():
    release, started = Event(), Event()
    class Builder(_FakeIndexBuilder):
        def index(self, key, layout):
            assert torch.is_inference_mode_enabled()
            started.set()
            assert release.wait(5)
            return super().index(key, layout)
    builder = Builder()
    cache = cache_for(builder)
    try:
        for layer in range(2):
            key = torch.full((1, 66, 1, 16), float(layer))
            cache.update_prefill(layer_idx=layer, key=key, value=key, token_range=(0, 66))
            cache.finish_prefill_layer(layer_idx=layer)
        assert started.wait(5)
        assert cache._layer_indices == [None, None]
        release.set()
        cache.finalize_prefill()
        assert all(index is not None for index in cache._layer_indices)
        assert cache._pipeline.stats()['completed'] == 2
        assert [call[0][0, 0, 0, 0].item() for call in builder.calls] == [0, 1]
    finally:
        release.set()
        cache.close()


def test_cache_close_drains_failure_before_staging_close():
    class Builder:
        def enqueue_layer(self, **kwargs):
            def fail():
                with kwargs['config'].staging.lease():
                    raise ValueError('injected build error')
            return FakeIndexTicket(fail)
    cache = cache_for(Builder(), layers=1)
    key = torch.zeros(1, 66, 1, 16)
    cache.update_prefill(layer_idx=0, key=key, value=key, token_range=(0, 66))
    cache.finish_prefill_layer(layer_idx=0)
    with pytest.raises(ValueError, match='injected build error'):
        cache.close()
    assert cache._closed
    cache.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA driver is unavailable')
def test_cuda_pipeline_source_stream_reorder_and_pooled_cleanup():
    from adaptive_imi.index.native_builder import NativeGpuIMIIndexBuilder
    pool = PinnedOutputPool(12288)
    cache = cache_for(NativeGpuIMIIndexBuilder(), device='cuda:0',
                      layers=3, host_pool=pool, prefill_timing=True)
    source_stream = torch.cuda.Stream()
    sources = []
    try:
        with torch.cuda.stream(source_stream):
            for layer in range(3):
                key = torch.randn(1, 66, 1, 16, device='cuda:0', dtype=torch.float16)
                value = key + 1
                sources.append((key, value))
                cache.update_prefill(layer_idx=layer, key=key, value=value, token_range=(0, 66))
                cache.finish_prefill_layer(layer_idx=layer)
                cache.after_prefill_layer()
                # Slots are initialized lazily and released by finalize_prefill.
                assert cache._build_stream.cuda_stream != source_stream.cuda_stream
                initialized = [slot for slot in cache._staging if slot.stream is not None]
                assert initialized
                assert all(slot.stream.cuda_stream not in {
                    cache._build_stream.cuda_stream, source_stream.cuda_stream
                } for slot in initialized)
        cache.finalize_prefill()
        assert all(slot.stream is None and slot.keys is None and slot.values is None
                   and slot.token_ids is None for slot in cache._staging)
        assert len(cache.prefill_timing_rows) == 3
        for row in cache.prefill_timing_rows:
            assert set(row['cuda_spans_ms']) == {'source_dependency', 'native_build', 'raw_kv_d2h', 'metadata_d2h'}
            assert all(ms >= 0 for ms in row['cuda_spans_ms'].values())
            assert any(stage['stage'] == 'cpu_reorder' for stage in row['host_stages'])
        for layer, (key, value) in enumerate(sources):
            index = cache.layer_index(layer)
            ids = index.token_ids_by_cluster[0].cpu().long()
            torch.testing.assert_close(index.list_keys[0, 0], key[0, 1:65, 0].cpu()[ids], rtol=0, atol=0)
            torch.testing.assert_close(index.list_values[0, 0], value[0, 1:65, 0].cpu()[ids], rtol=0, atol=0)
    finally:
        cache.close()
    assert pool.stats()['active_leases'] == 0
    assert pool.stats()['allocations'] == 3
    pool.clear()

def test_gpu_phase_is_submitted_on_caller_without_waiting_for_reorder():
    from threading import get_ident
    from adaptive_imi.index.staging import RawKVStaging
    started, release = Event(), Event()
    caller = get_ident()
    slots, submit_threads, finish_threads = [], [], []
    reference = _FakeIndexBuilder()
    class Task:
        def __init__(self, kwargs):
            self.kwargs = kwargs
            self.guard = kwargs['config'].staging.lease()
            self.guard.__enter__()
        def finish(self):
            finish_threads.append(get_ident())
            started.set()
            try:
                assert release.wait(5)
                return reference.index(self.kwargs['key'], self.kwargs['layout'])
            finally:
                self.guard.__exit__(None, None, None)
        def cancel(self):
            self.guard.__exit__(None, None, None)
    class Builder:
        def enqueue_layer(self, **kwargs):
            slots.append(kwargs['config'].staging)
            submit_threads.append(get_ident())
            return Task(kwargs)
    cache = cache_for(Builder())
    try:
        for layer in range(2):
            key = torch.full((1, 66, 1, 16), float(layer))
            cache.update_prefill(layer_idx=layer, key=key, value=key, token_range=(0, 66))
            cache.finish_prefill_layer(layer_idx=layer)
        assert started.wait(5)
        assert submit_threads == [caller, caller]
        assert len({id(slot) for slot in slots}) == 2
        assert cache._layer_indices == [None, None]
        release.set()
        cache.finalize_prefill()
        assert all(thread != caller for thread in finish_threads)
        assert len(cache._free_staging) == 2
        assert not cache._inflight_staging
    finally:
        release.set()
        cache.close()


def test_pending_native_task_failure_releases_slot_after_join():
    from types import SimpleNamespace
    from adaptive_imi.index.native_builder import PendingIndexBuild
    from adaptive_imi.index.staging import RawKVStaging
    staging = RawKVStaging()
    lease = staging.lease()
    lease.__enter__()
    joined = []
    def fail(*args):
        assert joined == [True]
        raise ValueError('bad reorder')
    task = PendingIndexBuild(SimpleNamespace(list_keys=None, list_values=None), None,
                             fail, staging, lease,
                             SimpleNamespace(synchronize=lambda: joined.append(True)),
                             None, (object(),), None)
    with ThreadPoolExecutor(1) as worker:
        with pytest.raises(RuntimeError, match='KV reorder invocation failed'):
            worker.submit(task.finish).result(timeout=5)
    assert task.finished and not task.sources
    with staging.lease():
        pass
    task.cancel()
    staging.close()
