"""CPU regression tests for engine capability decisions and backend registry contracts."""

from __future__ import annotations

from dataclasses import dataclass
from unittest.mock import patch

import pytest

from adaptive_imi import AdaptiveIMIConfig, LLM, SamplingParams
from adaptive_imi.attention.base import AttentionBackendCapabilities
from adaptive_imi.attention.registry import (
    _BACKENDS,
    create_backend,
    register_backend,
    registered_backends,
)
from adaptive_imi.engine.engine import InferenceEngine, resolve_decode_capture
from adaptive_imi.models.capabilities import ModelCapabilities, PayloadKind, PayloadSpec
from tests.fakes import FakeAttentionBackend, FakeModelAdapter


def _model_caps(*, graph_decode: bool, chunked_prefill: bool = False) -> ModelCapabilities:
    return ModelCapabilities(
        payload=PayloadSpec(PayloadKind.EXPLICIT_KV, 2, 4, 4),
        graph_decode=graph_decode,
        chunked_prefill=chunked_prefill,
    )


class _BackendNoCaps:
    pass


class _BackendNoGraph:
    capabilities = AttentionBackendCapabilities(graph_decode=False, chunked_prefill=False)


class _BackendWithGraph:
    capabilities = AttentionBackendCapabilities(graph_decode=True, chunked_prefill=True)


class _LegacyAdaptiveIMIBackend:
    name = "adaptive_imi"


def test_resolve_decode_capture_matrix():
    model_graph = _model_caps(graph_decode=True)
    model_no_graph = _model_caps(graph_decode=False)

    assert resolve_decode_capture(
        capture_decode=True,
        device="cpu",
        model_capabilities=model_graph,
        attention_backend=_BackendWithGraph(),
    ) is False

    assert resolve_decode_capture(
        capture_decode=False,
        device="cuda",
        model_capabilities=model_graph,
        attention_backend=_BackendWithGraph(),
    ) is False

    assert resolve_decode_capture(
        capture_decode=True,
        device="cuda",
        model_capabilities=model_graph,
        attention_backend=_BackendNoGraph(),
    ) is False

    # Unknown backend without capabilities must NOT be implicitly treated as graph-capable.
    assert resolve_decode_capture(
        capture_decode=True,
        device="cuda",
        model_capabilities=model_graph,
        attention_backend=_BackendNoCaps(),
    ) is False

    # Built-in AdaptiveIMIAttentionBackend explicitly declares graph_decode=True.
    from adaptive_imi.attention.adaptive_imi import AdaptiveIMIAttentionBackend
    assert resolve_decode_capture(
        capture_decode=True,
        device="cuda",
        model_capabilities=model_graph,
        attention_backend=AdaptiveIMIAttentionBackend(AdaptiveIMIConfig()),
    ) is True

    assert resolve_decode_capture(
        capture_decode=True,
        device="cuda",
        model_capabilities=model_graph,
        attention_backend=_BackendWithGraph(),
    ) is True

    with pytest.raises(NotImplementedError, match="does not support captured decode"):
        resolve_decode_capture(
            capture_decode=True,
            device="cuda",
            model_capabilities=model_no_graph,
            attention_backend=_BackendWithGraph(),
        )


def test_generate_uses_resolve_decode_capture_and_rechecks_swapped_backend():
    model = FakeModelAdapter()
    model.capabilities = _model_caps(graph_decode=True, chunked_prefill=True)

    class _ChunkedBackend(FakeAttentionBackend):
        capabilities = AttentionBackendCapabilities(graph_decode=True, chunked_prefill=True)

        def forward_prefill_chunk(self, query, key, value, *, layer_idx, session, start, end, total):
            return query

    engine = InferenceEngine(
        model,
        _ChunkedBackend(),
        tokenizer=None,
        prefill_chunk_size=1,
        device="cpu",
    )

    with patch("adaptive_imi.engine.engine.resolve_decode_capture", wraps=resolve_decode_capture) as spy:
        out = engine.generate("hello", SamplingParams(max_tokens=2))
        assert len(out) == 1
        assert spy.call_count == 1

    # Swapping attention_backend after __init__ must re-validate chunked prefill capability.
    engine.attention_backend = FakeAttentionBackend()
    with pytest.raises(NotImplementedError, match="chunked prefill"):
        engine.generate("hello", SamplingParams(max_tokens=2))


def test_registry_reserved_names_and_validation():
    names = registered_backends()
    assert isinstance(names, tuple)
    assert "full" in names and "adaptive_imi" in names

    with pytest.raises(ValueError, match="reserved"):
        register_backend("full", lambda **kw: None)
    with pytest.raises(ValueError, match="reserved"):
        register_backend("adaptive_imi", lambda **kw: None)
    with pytest.raises(ValueError):
        register_backend("", lambda **kw: None)
    with pytest.raises(ValueError):
        register_backend(" bad ", lambda **kw: None)
    with pytest.raises(TypeError):
        register_backend("not_callable_demo", 123)  # type: ignore[arg-type]


def test_registry_config_type_and_duplicate_registration():
    @dataclass(frozen=True)
    class _DemoConfig:
        value: int = 1

    name = "_test_custom_backend_contract"
    try:
        register_backend(name, lambda *, config=None, **kw: ("ok", config), config_type=_DemoConfig)
        assert create_backend(name, config=_DemoConfig(7)) == ("ok", _DemoConfig(7))
        with pytest.raises(TypeError):
            create_backend(name, config={"wrong": True})
        with pytest.raises(ValueError, match="already registered"):
            register_backend(name, lambda **kw: None)
    finally:
        _BACKENDS.pop(name, None)


def test_builtin_config_contracts_and_llm_conflicts():
    with pytest.raises(TypeError):
        create_backend("adaptive_imi", config={"not": "AdaptiveIMIConfig"})
    with pytest.raises(ValueError):
        create_backend("full", config=AdaptiveIMIConfig())

    with pytest.raises(ValueError, match="conflicts"):
        LLM(
            model_adapter=FakeModelAdapter(),
            backend=FakeAttentionBackend(),
            method_config=AdaptiveIMIConfig(),
            device="cpu",
        )
    with pytest.raises(ValueError, match="aliases"):
        LLM(
            model_adapter=FakeModelAdapter(),
            imi_config=AdaptiveIMIConfig(),
            method_config=AdaptiveIMIConfig(),
            device="cpu",
        )
    with pytest.raises(ValueError):
        LLM(
            model_adapter=FakeModelAdapter(),
            attention_backend="full",
            method_config=AdaptiveIMIConfig(),
            device="cpu",
        )
