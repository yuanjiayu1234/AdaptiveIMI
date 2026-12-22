"""D2H ownership and producer-stream ordering regression tests."""
from types import SimpleNamespace

import pytest
import torch

from adaptive_imi.index.layout import PrefillLayout
from adaptive_imi.index.native_builder import NativeGpuIMIIndexBuilder
from adaptive_imi.index.partition import build_sequential_rope_partition
from adaptive_imi.index.staging import RawKVStaging
from tests.fakes import build_native_layer



def _build(builder, staging, key, value):
    layout = PrefillLayout.from_kv(key, static_prefix_tokens=1, static_suffix_tokens=1,
                                   token_counts=[int(key.shape[1])] * int(key.shape[0]))
    return build_native_layer(
        builder, key=key, value=value, layout=layout, staging=staging,
        partition_spec=build_sequential_rope_partition(kv_heads=int(key.shape[2]), head_dim=int(key.shape[3])),
        explicit_k_values=(1,) * 8, kmeans_iters=2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA driver is unavailable")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("fail", [False, True])
def test_raw_kv_copy_joins_on_success_and_failure(dtype, fail):
    def broken(*args):
        raise ValueError("injected build failure")
    builder = NativeGpuIMIIndexBuilder() if not fail else NativeGpuIMIIndexBuilder(builder_module=SimpleNamespace(
            run_hybrid_8way_kmeans=broken, reorder_raw_kv_by_token_ids_bthd=lambda *args: None))
    staging = RawKVStaging()
    producer = torch.cuda.Stream()
    try:
        with torch.cuda.stream(producer):
            key = torch.arange(2 * 66 * 2 * 16, device="cuda:0", dtype=torch.float32)
            key = key.reshape(2, 66, 2, 16).to(dtype)
            value = key + 8
            # The indexed middle of a batch is not contiguous, so the copy must compact it.
            assert not key[:, 1:-1].is_contiguous()
            if fail:
                with pytest.raises(RuntimeError, match="index builder invocation failed"):
                    _build(builder, staging, key, value)
            else:
                _build(builder, staging, key, value)
            # Snapshot before any subsequent CUDA->CPU reference copy can synchronize.
            actual_key, actual_value = staging.keys.clone(), staging.values.clone()
            assert staging.keys.is_pinned() and staging.values.is_pinned()
            torch.testing.assert_close(actual_key, key[:, 1:-1].cpu(), rtol=0, atol=0)
            torch.testing.assert_close(actual_value, value[:, 1:-1].cpu(), rtol=0, atol=0)
        # The build released its lease on both paths.
        with staging.lease():
            pass
    finally:
        staging.close()


def test_staging_rejects_overlapping_use_and_releases_after_error():
    staging = RawKVStaging()
    with pytest.raises(ValueError, match="injected"):
        with staging.lease():
            with pytest.raises(RuntimeError, match="already in use"):
                with staging.lease():
                    pass
            with pytest.raises(RuntimeError, match="during a build"):
                staging.close()
            raise ValueError("injected")
    with staging.lease():
        pass
    staging.close()
    staging.close()
    with pytest.raises(RuntimeError, match="closed"):
        with staging.lease():
            pass


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA driver is unavailable")
def test_staging_reuses_buffers_and_isolates_requests():
    builder = NativeGpuIMIIndexBuilder()
    first, second = RawKVStaging(), RawKVStaging()
    try:
        producer = torch.cuda.Stream()
        with torch.cuda.stream(producer):
            key = torch.arange(66 * 16, device="cuda:0", dtype=torch.float16).reshape(1, 66, 1, 16)
            _build(builder, first, key, key + 1)
            snapshot = first.keys.clone()
            pointers = (first.keys.data_ptr(), first.values.data_ptr())
            stream = first.stream
            _build(builder, second, key + 2, key + 3)
            _build(builder, first, key + 4, key + 5)
            assert (first.keys.data_ptr(), first.values.data_ptr()) == pointers
            assert first.stream is stream
            torch.testing.assert_close(first.keys, snapshot + 4, rtol=0, atol=0)
            torch.testing.assert_close(second.keys, snapshot + 2, rtol=0, atol=0)
            assert first.keys.data_ptr() != second.keys.data_ptr()
            with first.lease():
                with pytest.raises(ValueError, match="changed within request"):
                    first.prepare(key[:, :4])
    finally:
        first.close()
        second.close()
    assert first.keys is None and first.values is None and first.stream is None
