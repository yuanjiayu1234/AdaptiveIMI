from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from adaptive_imi import SamplingParams
from adaptive_imi.engine.decode_loop import DecodeLoop
from adaptive_imi.engine.engine import InferenceEngine
from adaptive_imi.kernels.sampling_ops import FlashInferSamplingOps
from adaptive_imi.attention.full import FullAttentionBackend
from adaptive_imi.kernels.bundle import KernelBundle
from adaptive_imi.config.request import RequestContext
from tests.fakes import FakeModelAdapter, FakeAttentionBackend
from tests.test_full_attention import _FakeOps, _FakeAttention


def test_session_sampler_is_used_for_non_greedy():
    calls = []
    def sample(logits, **kwargs):
        calls.append(dict(kwargs, seed=kwargs["seed"].clone()))
        return torch.tensor([3])
    session = SimpleNamespace(kernels=SimpleNamespace(sampling=SimpleNamespace(sample=sample)))
    engine = InferenceEngine(FakeModelAdapter(), FakeAttentionBackend(), tokenizer=None, device="cpu")
    params = SamplingParams(temperature=0.7, top_k=4, top_p=0.9)
    sampler = engine._make_sampler(params, session, 1)
    assert sampler(torch.zeros((1, 1, 8))).tolist() == [[3]]
    assert sampler(torch.zeros((1, 1, 8))).tolist() == [[3]]
    assert [{k: v for k, v in call.items() if k not in ("seed", "offset")} for call in calls] == [
        dict(temperature=0.7, top_k=4, top_p=0.9)] * 2
    # The seed lives in a tensor the sampler advances, so a captured step resamples.
    assert calls[1]["seed"].tolist() == [calls[0]["seed"].item() + 1]
    assert calls[0]["offset"] is calls[1]["offset"] and calls[0]["offset"].tolist() == [0]
    greedy = engine._make_sampler(SamplingParams(), session, 1)
    assert greedy(torch.zeros((1, 1, 8))).tolist() == [[0]]


def test_loop_refuses_to_step_past_max_tokens():
    first = torch.zeros((1, 1), dtype=torch.long)
    loop = DecodeLoop(FakeModelAdapter(), lambda query, key, value, **_: query,
                      lambda logits: logits.argmax(-1).view(-1, 1), first, [3], 3, capture=False)
    with loop.stream():
        loop.step()
        loop.step()
        with pytest.raises(RuntimeError, match="max_tokens"):
            loop.step()
    assert loop.steps == 2


def test_failed_session_initialization_closes_cache():
    backend = FullAttentionBackend(kernels=KernelBundle(
        model=_FakeOps(), attention=_FakeAttention(), sampling=_FakeOps()))
    request = RequestContext(2, (2, 3), 8, 2, "cpu")
    with patch("adaptive_imi.attention.full.FullKVCache") as cache:
        cache.return_value.begin_prefill.side_effect = ValueError("ragged")
        with pytest.raises(ValueError, match="ragged"):
            backend.create_session(FakeModelAdapter.config, request)
        cache.return_value.close.assert_called_once()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU validation deferred")
def test_native_sampling_topk_and_unfiltered_distribution():
    ops = FlashInferSamplingOps()
    logits = torch.tensor([[[0., 1., 2., 3.]]], device="cuda").expand(4096, -1, -1).contiguous()
    result = ops.sample(logits, temperature=0.8, top_p=1., top_k=1)
    assert bool((result == 3).all())
    torch.manual_seed(37)
    result = ops.sample(logits, temperature=2., top_p=1., top_k=-1)
    observed = torch.bincount(result.long(), minlength=4).float() / result.numel()
    expected = torch.softmax(logits[0, 0] / 2., dim=-1)
    torch.testing.assert_close(observed, expected, atol=0.04, rtol=0.)


def test_phase_observer_separates_first_token_from_decode_steps():
    marks = []
    class Observer:
        def mark(self, name):
            marks.append(name)
    class Backend(FakeAttentionBackend):
        def create_session(self, *args):
            session = super().create_session(*args)
            session.phase_observer = Observer()
            return session
    backend = Backend()
    engine = InferenceEngine(FakeModelAdapter(), backend, tokenizer=None, device='cpu')
    engine.generate('test', SamplingParams(max_tokens=3, ignore_eos=True))
    assert marks == ['first_token_end', 'first_decode_end', 'decode_loop_end']


def test_phase_observer_handles_single_output_token():
    marks = []
    class Backend(FakeAttentionBackend):
        def create_session(self, *args):
            session = super().create_session(*args)
            session.phase_observer = SimpleNamespace(mark=marks.append)
            return session
    engine = InferenceEngine(FakeModelAdapter(), Backend(), tokenizer=None, device='cpu')
    engine.generate('test', SamplingParams(max_tokens=1, ignore_eos=True))
    assert marks == ['first_token_end', 'decode_loop_end']
