from types import SimpleNamespace

import pytest
import torch

from adaptive_imi import LLM, SamplingParams, AdaptiveIMIConfig
from adaptive_imi.attention.adaptive_imi import AdaptiveIMIAttentionBackend, AdaptiveIMISession
from adaptive_imi.attention.full import FullAttentionSession
from adaptive_imi.config.request import RequestContext
from adaptive_imi.kernels.bundle import KernelBundle
from tests.fakes import FakeModelAdapter, FakeAttentionBackend
from tests.test_kernels import _FakeOps, _FakeIndexBuilder, _FakeProvider


@pytest.mark.parametrize("length", [1, 68, 69, 2047, 2048, 2049])
def test_request_routing_before_native_loading(length):
    provider = _FakeProvider(KernelBundle(model=_FakeOps(), attention=_FakeOps(),
        sampling=_FakeOps(), adaptive_imi=_FakeOps(), index_builder=_FakeIndexBuilder()))
    backend = AdaptiveIMIAttentionBackend(AdaptiveIMIConfig(), kernel_provider=provider)
    request = RequestContext(1, (length,), length + 4, 4, "cpu")
    session = backend.create_session(FakeModelAdapter.config, request)
    assert isinstance(session, FullAttentionSession if length < 2048 else AdaptiveIMISession)
    assert provider.calls == [(False, False) if length < 2048 else (True, True)]
    backend.close_session(session)


class ScriptedModel(FakeModelAdapter):
    tokenizer = SimpleNamespace(eos_token_id=9)

    def __init__(self, steps):
        self.steps = steps
        self.calls = 0

    def sample(self, logits, sampling_params):
        result = torch.tensor(self.steps[self.calls]).view(-1, 1)
        self.calls += 1
        return result

    def decode(self, token_ids):
        return ["".join({1: "ab", 2: "cd", 3: "ef", 9: ""}[t] for t in row)
                for row in token_ids.tolist()]


def run(model, params, prompts):
    backend = FakeAttentionBackend()
    outputs = LLM(model_adapter=model, backend=backend, device="cpu").generate(prompts, params)
    assert backend.events[-1][0] == "close_session"
    return outputs


def test_independent_batch_eos():
    model = ScriptedModel([[9, 1], [1, 9]])
    outputs = run(model, SamplingParams(max_tokens=5), ["a", "b"])
    assert model.calls == 2
    assert [o.outputs[0].token_ids for o in outputs] == [[9], [1, 9]]
    assert all(o.outputs[0].finish_reason == "stop" for o in outputs)


def test_ignore_eos_and_length():
    model = ScriptedModel([[9], [1]])
    output = run(model, SamplingParams(max_tokens=2, ignore_eos=True), "a")[0].outputs[0]
    assert output.token_ids == [9, 1]
    assert output.finish_reason == "length"


def test_stop_spans_tokens_and_keeps_consumed_token_ids():
    model = ScriptedModel([[1], [2], [3]])
    output = run(model, SamplingParams(max_tokens=3, stop=["bc"]), "a")[0].outputs[0]
    assert model.calls == 2
    assert output.text == "a"
    assert output.token_ids == [1, 2]
    assert output.finish_reason == "stop"


def test_late_stop_matches_full_decode_reference():
    steps = [[1]] * 40 + [[2], [3]] + [[1]] * 8
    output = run(ScriptedModel(steps), SamplingParams(max_tokens=50, stop=["cdef", "zz"]), "a")[0].outputs[0]
    assert output.token_ids == [1] * 40 + [2, 3]
    assert output.text == "ab" * 40
    assert output.finish_reason == "stop"


class CudaScriptedModel(ScriptedModel):
    def sample(self, logits, sampling_params):
        return super().sample(logits, sampling_params).cuda()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="lagged stop check requires CUDA")
@pytest.mark.parametrize("steps,params,tokens,text,reason", [
    ([[9]] + [[1]] * 7, dict(), [9], "", "stop"),
    ([[1]] * 5 + [[9]] + [[1]] * 2, dict(), [1] * 5 + [9], "ab" * 5, "stop"),
    ([[1]] * 7 + [[9]], dict(), [1] * 7 + [9], "ab" * 7, "stop"),
    ([[1]] * 8, dict(), [1] * 8, "ab" * 8, "length"),
    ([[1], [2], [3]] + [[1]] * 5, dict(stop=["bc"]), [1, 2], "a", "stop"),
])
def test_lagged_stop_check_discards_overrun(steps, params, tokens, text, reason):
    model = CudaScriptedModel(steps)
    backend = FakeAttentionBackend()
    llm = LLM(model_adapter=model, backend=backend, device="cuda")
    llm.engine.capture_decode = False  # tokens come from a host script
    output = llm.generate("a", SamplingParams(max_tokens=8, **params))[0].outputs[0]
    assert (output.token_ids, output.text, output.finish_reason) == (tokens, text, reason)
    assert len(tokens) <= model.calls <= 8


@pytest.mark.skipif(not torch.cuda.is_available(), reason="lagged stop check requires CUDA")
def test_lagged_stop_check_independent_batch_rows():
    model = CudaScriptedModel([[9, 1], [1, 1], [1, 9], [1, 1], [1, 1]])
    llm = LLM(model_adapter=model, backend=FakeAttentionBackend(), device="cuda")
    llm.engine.capture_decode = False  # tokens come from a host script
    outputs = llm.generate(["a", "b"], SamplingParams(max_tokens=5))
    assert [o.outputs[0].token_ids for o in outputs] == [[9], [1, 1, 9]]


def test_invalid_empty_stop():
    with pytest.raises(ValueError):
        SamplingParams(stop=[""]).validate()
