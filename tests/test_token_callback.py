import pytest
import torch

from adaptive_imi import LLM, SamplingParams
from tests.fakes import FakeAttentionBackend
from tests.test_routing_and_stopping import ScriptedModel


@pytest.mark.parametrize('params', [SamplingParams(max_tokens=3, ignore_eos=True),
                                  SamplingParams(max_tokens=3, stop=['bc'])])
def test_callback_matches_returned_tokens_per_row(params):
    seen = [[], []]
    llm = LLM(model_adapter=ScriptedModel([[1, 9], [2, 1], [3, 2]]),
              backend=FakeAttentionBackend(), device='cpu')
    result = llm.generate(['a', 'b'], params, on_token=lambda row, token: seen[row].append(token))
    assert seen == [r.outputs[0].token_ids for r in result]


def test_callback_failure_closes_session():
    backend = FakeAttentionBackend()
    llm = LLM(model_adapter=ScriptedModel([[1]]), backend=backend, device='cpu')
    def fail(row, token):
        raise RuntimeError('callback failed')
    with pytest.raises(RuntimeError, match='callback failed'):
        llm.generate('a', SamplingParams(max_tokens=1), on_token=fail)
    assert backend.events[-1][0] == 'close_session'


def test_invalid_callback_rejected_before_session():
    backend = FakeAttentionBackend()
    llm = LLM(model_adapter=ScriptedModel([[1]]), backend=backend, device='cpu')
    with pytest.raises(TypeError, match='on_token'):
        llm.generate('a', SamplingParams(), on_token=3)
    assert backend.events == []


def test_first_token_delivered_before_finalize_prefill_and_prepare_decode():
    timeline = []

    class RecordingBackend(FakeAttentionBackend):
        def finalize_prefill(self, session):
            timeline.append('finalize_prefill')
            super().finalize_prefill(session)

        def prepare_decode(self, session):
            timeline.append('prepare_decode')
            super().prepare_decode(session)

    backend = RecordingBackend()
    llm = LLM(model_adapter=ScriptedModel([[1], [2], [3]]), backend=backend, device='cpu')
    result = llm.generate(
        'a',
        SamplingParams(max_tokens=3, ignore_eos=True),
        on_token=lambda row, token: timeline.append(('token', row, token)),
    )
    assert result[0].outputs[0].token_ids == [1, 2, 3]
    assert timeline == [
        ('token', 0, 1),
        'finalize_prefill',
        'prepare_decode',
        ('token', 0, 2),
        ('token', 0, 3),
    ]


def test_first_token_callback_error_skips_decode_setup_and_closes_session():
    backend = FakeAttentionBackend()
    llm = LLM(model_adapter=ScriptedModel([[1], [2]]), backend=backend, device='cpu')

    def fail(row, token):
        raise RuntimeError('first token boom')

    with pytest.raises(RuntimeError, match='first token boom'):
        llm.generate('a', SamplingParams(max_tokens=2, ignore_eos=True), on_token=fail)
    event_names = [e[0] for e in backend.events]
    assert 'finalize_prefill' not in event_names
    assert 'prepare_decode' not in event_names
    assert event_names[-1] == 'close_session'


@pytest.mark.parametrize('params,script,reason', [
    (SamplingParams(max_tokens=1, ignore_eos=True), [[1]], 'length'),
    (SamplingParams(max_tokens=4, ignore_eos=False), [[9], [2]], 'stop'),
])
def test_single_token_or_immediate_eos_skips_finalize_and_prepare(params, script, reason):
    backend = FakeAttentionBackend()
    llm = LLM(model_adapter=ScriptedModel(script), backend=backend, device='cpu')
    seen = []
    result = llm.generate('a', params, on_token=lambda row, tok: seen.append(tok))
    assert seen == result[0].outputs[0].token_ids
    assert result[0].outputs[0].finish_reason == reason
    event_names = [e[0] for e in backend.events]
    assert 'finalize_prefill' not in event_names
    assert 'prepare_decode' not in event_names
    assert event_names[-1] == 'close_session'


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA unavailable')
@pytest.mark.parametrize('ignore_eos', [False, True])
def test_cuda_callback_without_per_step_wait(ignore_eos):
    from tests.test_routing_and_stopping import CudaScriptedModel
    seen = [[], []]
    model = CudaScriptedModel([[1,9],[9,1],[2,2],[3,3]])
    llm = LLM(model_adapter=model, backend=FakeAttentionBackend(), device='cuda')
    llm.engine.capture_decode = False
    result = llm.generate(['a','b'],SamplingParams(max_tokens=4,ignore_eos=ignore_eos),
                          on_token=lambda row,token:seen[row].append(token))
    assert seen == [r.outputs[0].token_ids for r in result]

@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA unavailable')
def test_callback_inside_captured_generation_matches_returned_tokens():
    from tests.test_decode_loop_cuda import _llm
    llm = _llm()
    seen=[]
    result=llm.generate('a prompt of some length',SamplingParams(max_tokens=24,ignore_eos=True),
                        on_token=lambda row,token:seen.append((row,token)))
    assert seen==[(0,t) for t in result[0].outputs[0].token_ids]

@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA unavailable')
def test_cuda_callback_exception_drains_graph_and_pinned_leases():
    import gc
    from tests.test_decode_loop_cuda import _llm, _RecordingSparseBackend
    llm=_llm();backend=_RecordingSparseBackend();llm.engine.attention_backend=backend
    prompt='abcdefghijklmnopqrstuvwxyz'
    params=SamplingParams(max_tokens=24,ignore_eos=True)
    llm.generate(prompt,params)
    def live_bytes():
        torch.cuda.synchronize()
        gc.collect()
        # Each captured request can use a different stream. Exclude the cuBLAS
        # workspace cached per stream from both measurements. Keep live tensors
        # and CUDA graph allocations visible to the strict equality check.
        clear = getattr(torch._C, "_cuda_clearCublasWorkspaces", None)
        if clear is not None:
            clear()
        return torch.cuda.memory_allocated()

    baseline=live_bytes()
    calls=[]
    def fail(row,token):
        calls.append(token)
        if len(calls)==7:raise RuntimeError('injected CUDA callback failure')
    with pytest.raises(RuntimeError,match='injected CUDA callback failure'):
        llm.generate(prompt,params,on_token=fail)
    after_failure=live_bytes()
    assert backend.host_pool.stats()['active_leases']==0
    assert after_failure==baseline
    # A new request must remain usable and not inherit abandoned state.
    assert len(llm.generate(prompt,params)[0].outputs[0].token_ids)==24
