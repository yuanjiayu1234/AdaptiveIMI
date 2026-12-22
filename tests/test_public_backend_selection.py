import pytest

from adaptive_imi import LLM, AdaptiveIMIConfig, SamplingParams
from adaptive_imi.attention.full import FullAttentionBackend
from adaptive_imi.attention.adaptive_imi import AdaptiveIMIAttentionBackend
from tests.fakes import FakeModelAdapter, FakeAttentionBackend


@pytest.mark.parametrize("name,expected", [("full", FullAttentionBackend),
                                           ("adaptive_imi", AdaptiveIMIAttentionBackend)])
def test_construct_backend_without_loading_cuda(name, expected):
    llm = LLM(model_adapter=FakeModelAdapter(), attention_backend=name, device="cpu")
    assert isinstance(llm.engine.attention_backend, expected)


@pytest.mark.parametrize("options", [dict(attention_backend="unknown"),
    dict(attention_backend="full", imi_config=AdaptiveIMIConfig()),
    dict(backend=FakeAttentionBackend(), attention_backend="full")])
def test_reject_conflicting_or_unknown_options(options):
    with pytest.raises(ValueError):
        LLM(model_adapter=FakeModelAdapter(), device="cpu", **options)


def test_reject_unimplemented_partition():
    with pytest.raises(NotImplementedError):
        AdaptiveIMIConfig(partition="raw_sequential").validate()


def test_short_default_backend_can_run_with_only_dense_kernels():
    from adaptive_imi.kernels.bundle import KernelBundle
    from adaptive_imi.kernels.provider import NativeCudaKernelProvider
    from tests.test_full_attention import _FakeAttention, _FakeOps

    class Model(FakeModelAdapter):
        def layer_forward(self, layer_idx, hidden_states, positions, attention, *, prefill):
            import torch
            qkv = torch.zeros((*hidden_states.shape[:2], 2, 4))
            return attention(qkv, qkv, qkv, layer_idx=layer_idx, prefill=prefill).reshape_as(hidden_states)

    provider = NativeCudaKernelProvider(model_ops=_FakeOps(), attention_ops=_FakeAttention(),
                                       sampling_ops=_FakeOps())
    llm = LLM(model_adapter=Model(), kernel_provider=provider, device="cpu")
    output = llm.generate("short", SamplingParams(max_tokens=2))
    assert output[0].outputs[0].token_ids == [0, 0]


@pytest.mark.parametrize("limit", [0, 9, None])
def test_model_length_rejected_before_session_allocation(limit):
    from dataclasses import replace
    model = FakeModelAdapter()
    model.config = replace(model.config, max_position_embeddings=8)
    backend = FakeAttentionBackend()
    llm = LLM(model_adapter=model, backend=backend, max_model_len=limit, device="cpu")
    with pytest.raises(ValueError):
        llm.generate("prompt", SamplingParams(max_tokens=7))
    assert backend.events == []
