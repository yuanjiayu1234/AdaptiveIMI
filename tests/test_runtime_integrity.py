"""CPU tests for runtime file integrity, subclass/monkeypatch guards, frozen config, and csrc hashes."""

from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
from pathlib import Path
import warnings

import pytest

from adaptive_imi import AdaptiveIMIConfig, SamplingParams
from adaptive_imi.attention.adaptive_imi import AdaptiveIMIAttentionBackend
from adaptive_imi.cache.adaptive_imi import AdaptiveIMIKVCache
from adaptive_imi.engine.engine import InferenceEngine
from adaptive_imi.kernels.native import extension_name_for_sources
from adaptive_imi.protected.integrity import (
    ALLOW_MODIFIED_ENV,
    reset_integrity_cache,
    verify_protected_integrity,
    verify_runtime_methods,
)
from tests.fakes import FakeModelAdapter
from tools import protect


def _make_isolated_protected_tree(tmp_path: Path) -> tuple[Path, Path]:
    scope = protect.SCOPES["adaptive_imi"]
    for rel in scope.exact_files:
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(f"# {rel}\n", encoding="utf-8")
    for rel_dir in scope.directories:
        p = tmp_path / rel_dir / "sample.py"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(f"# {rel_dir}\n", encoding="utf-8")
    lock_path = tmp_path / scope.lock_relpath
    assert protect.update(owner=True, method="adaptive_imi", root=tmp_path, lock_path=lock_path) == 0
    return tmp_path, lock_path


def test_runtime_file_integrity_blocks_tamper_and_warns_when_allowed(tmp_path: Path, monkeypatch):
    root, lock_path = _make_isolated_protected_tree(tmp_path)
    reset_integrity_cache()
    monkeypatch.delenv(ALLOW_MODIFIED_ENV, raising=False)

    ok_report = verify_protected_integrity(force=True, root=root, lock_path=lock_path)
    assert ok_report.ok is True and ok_report.modified is False

    (root / "adaptive_imi/attention/adaptive_imi.py").write_text("# modified\n", encoding="utf-8")
    reset_integrity_cache()
    with pytest.raises(RuntimeError, match="integrity check failed"):
        verify_protected_integrity(force=True, root=root, lock_path=lock_path)

    monkeypatch.setenv(ALLOW_MODIFIED_ENV, "1")
    reset_integrity_cache()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        warned = verify_protected_integrity(force=True, root=root, lock_path=lock_path)
    assert warned.ok is False and warned.modified is True
    assert any("modified=True" in str(w.message) for w in caught)

    # JSON null lock must never be accepted as intact.
    monkeypatch.delenv(ALLOW_MODIFIED_ENV, raising=False)
    lock_path.write_text("null\n", encoding="utf-8")
    reset_integrity_cache()
    with pytest.raises(RuntimeError, match="top-level JSON must be an object"):
        verify_protected_integrity(force=True, root=root, lock_path=lock_path)

    # Invalid UTF-8 lock must be caught cleanly (and warn instead of crashing when ALLOW_MODIFIED=1).
    lock_path.write_bytes(b"\xff\xfe\x00")
    reset_integrity_cache()
    with pytest.raises(RuntimeError, match="unreadable/malformed"):
        verify_protected_integrity(force=True, root=root, lock_path=lock_path)
    monkeypatch.setenv(ALLOW_MODIFIED_ENV, "1")
    reset_integrity_cache()
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        bad_utf8 = verify_protected_integrity(force=True, root=root, lock_path=lock_path)
    assert bad_utf8.ok is False and bad_utf8.modified is True


def test_subclass_cannot_override_protected_methods_including_multilevel_and_mixin():
    with pytest.raises(TypeError, match="cannot override protected"):
        class _DirectOverride(AdaptiveIMIAttentionBackend):
            def decode_step(self, *args, **kwargs):
                return None

    class _AllowedHelper(AdaptiveIMIAttentionBackend):
        def custom_helper(self):
            return 42

    backend = _AllowedHelper(AdaptiveIMIConfig())
    assert backend.custom_helper() == 42
    assert backend.modified is False

    with pytest.raises(TypeError, match="cannot override protected"):
        class _MultiLevelOverride(_AllowedHelper):
            def forward_decode(self, *args, **kwargs):
                return None

    class _BadMixin:
        def prepare_decode(self, *args, **kwargs):
            return None

    with pytest.raises(TypeError, match="cannot override protected"):
        class _MixinOverride(_BadMixin, AdaptiveIMIAttentionBackend):
            pass

    with pytest.raises(TypeError, match="cannot override protected"):
        class _BadCacheSubclass(AdaptiveIMIKVCache):
            def prepare_decode(self):
                return None


def test_runtime_monkeypatch_detection_class_instance_code_delete_and_descriptor():
    backend = AdaptiveIMIAttentionBackend(AdaptiveIMIConfig())
    verify_runtime_methods(backend)

    # 1. Instance attribute shadowing (including create_session caught at engine.generate entry)
    backend.create_session = lambda *a, **kw: None
    try:
        engine = InferenceEngine(FakeModelAdapter(), backend, tokenizer=None, device="cpu")
        with pytest.raises(RuntimeError, match="shadows protected"):
            engine.generate("hello", SamplingParams(max_tokens=1))
    finally:
        del backend.__dict__["create_session"]

    backend.decode_step = lambda *a, **kw: None
    try:
        with pytest.raises(RuntimeError, match="shadows protected"):
            verify_runtime_methods(backend)
    finally:
        del backend.__dict__["decode_step"]

    # 2. Class method replacement
    original_decode = AdaptiveIMIAttentionBackend.__dict__["forward_decode"]
    try:
        AdaptiveIMIAttentionBackend.forward_decode = lambda *a, **kw: None
        with pytest.raises(RuntimeError, match="was replaced"):
            verify_runtime_methods(backend)
    finally:
        AdaptiveIMIAttentionBackend.forward_decode = original_decode

    # 3. Class method replaced with descriptor (staticmethod)
    try:
        AdaptiveIMIAttentionBackend.forward_decode = staticmethod(lambda *a, **kw: None)
        with pytest.raises(RuntimeError, match="was replaced"):
            verify_runtime_methods(backend)
    finally:
        AdaptiveIMIAttentionBackend.forward_decode = original_decode

    # 4. Deleting a protected method on the class
    try:
        delattr(AdaptiveIMIAttentionBackend, "forward_decode")
        with pytest.raises(RuntimeError, match="was deleted"):
            verify_runtime_methods(backend)
    finally:
        AdaptiveIMIAttentionBackend.forward_decode = original_decode

    # 5. In-place __code__ swap on the same function object
    original_code = original_decode.__code__

    def _replacement_fn(self, query, key, value, *, layer_idx, session):
        return query

    try:
        original_decode.__code__ = _replacement_fn.__code__
        with pytest.raises(RuntimeError, match="__code__ was modified"):
            verify_runtime_methods(backend)
    finally:
        original_decode.__code__ = original_code

    # 6. Cache class method replacement
    original_prepare = AdaptiveIMIKVCache.__dict__["prepare_decode"]
    try:
        AdaptiveIMIKVCache.prepare_decode = lambda self: None
        with pytest.raises(RuntimeError, match="was replaced"):
            verify_runtime_methods(AdaptiveIMIKVCache)
    finally:
        AdaptiveIMIKVCache.prepare_decode = original_prepare

    # Restored state passes cleanly.
    verify_runtime_methods(backend)
    verify_runtime_methods(AdaptiveIMIKVCache)


def test_adaptive_imi_config_is_frozen():
    cfg = AdaptiveIMIConfig()
    with pytest.raises(FrozenInstanceError):
        cfg.retrieval_budget = 0.5  # type: ignore[misc]
    updated = replace(cfg, retrieval_budget=0.5)
    assert updated.retrieval_budget == 0.5
    assert cfg.retrieval_budget == 0.1


def test_native_extension_name_tracks_source_and_header_hashes(tmp_path: Path):
    inc = tmp_path / "gather"
    inc.mkdir()
    cu = inc / "gather_copy.cu"
    hdr = inc / "copy_kernel.cuh"
    cu.write_text("// v1\n", encoding="utf-8")
    hdr.write_text("// h1\n", encoding="utf-8")

    name1 = extension_name_for_sources("adaptiveimi_gather_v2", ["gather/gather_copy.cu"], include=["gather"], csrc_root=tmp_path)
    assert name1.startswith("adaptiveimi_gather_v2_")
    assert len(name1.rsplit("_", 1)[1]) == 8

    hdr.write_text("// h2\n", encoding="utf-8")
    name2 = extension_name_for_sources("adaptiveimi_gather_v2", ["gather/gather_copy.cu"], include=["gather"], csrc_root=tmp_path)
    assert name2 != name1

    cu.write_text("// v2\n", encoding="utf-8")
    name3 = extension_name_for_sources("adaptiveimi_gather_v2", ["gather/gather_copy.cu"], include=["gather"], csrc_root=tmp_path)
    assert name3 != name2 and name3 != name1
