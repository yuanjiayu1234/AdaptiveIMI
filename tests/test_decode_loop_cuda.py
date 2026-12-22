"""The captured whole-step decode loop against the same body run uncaptured."""
import pytest
import torch

from adaptive_imi import AdaptiveIMIConfig, LLM, SamplingParams
from adaptive_imi.attention.adaptive_imi import AdaptiveIMIAttentionBackend
from adaptive_imi.attention.full import FullAttentionBackend
from adaptive_imi.kernels.attention_registry import AttentionOpsRegistry
from adaptive_imi.kernels.bundle import KernelBundle
from adaptive_imi.kernels.sampling_ops import FlashInferSamplingOps
from adaptive_imi.models.llama import LlamaModelAdapter
from tests.fakes import FakeAttentionBackend, FakeModelAdapter
from tests.test_native_cuda_cache import _IndexBuilder, _Ops, _native_bundle

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA Graphs require CUDA")


class _Tokenizer:
    eos_token_id = None

    def encode(self, prompt, add_special_tokens=True):
        return [1 + (ord(char) % 60) for char in prompt]

    def batch_decode(self, token_ids, skip_special_tokens=True):
        return [" ".join(map(str, row)) for row in token_ids]


def _llm(eos=None):
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(41)
    config = LlamaConfig(
        vocab_size=64, hidden_size=256, intermediate_size=512, num_hidden_layers=3,
        num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=256,
    )
    model = LlamaForCausalLM(config).eval().to(device="cuda:0", dtype=torch.float16)
    tokenizer = _Tokenizer()
    tokenizer.eos_token_id = eos
    bundle = KernelBundle(model=_Ops(), attention=AttentionOpsRegistry().create("fa2"),
                          sampling=FlashInferSamplingOps())
    return LLM(model_adapter=LlamaModelAdapter(model, tokenizer=tokenizer),
               backend=FullAttentionBackend(kernels=bundle), device="cuda:0")


def _generate(llm, params, *, capture, prompt="a prompt of some length"):
    llm.engine.capture_decode = capture
    torch.manual_seed(5)
    return llm.generate(prompt, params)[0].outputs[0]


@pytest.mark.parametrize("max_tokens", [1, 2, 3, 4, 40])
def test_captured_greedy_decode_matches_uncaptured(max_tokens):
    llm = _llm()
    params = SamplingParams(max_tokens=max_tokens, ignore_eos=True)
    reference = _generate(llm, params, capture=False)
    captured = _generate(llm, params, capture=True)
    assert len(reference.token_ids) == max_tokens
    assert captured.token_ids == reference.token_ids
    assert captured.finish_reason == "length"


def test_captured_decode_is_repeatable_across_requests():
    llm = _llm()
    params = SamplingParams(max_tokens=24, ignore_eos=True)
    first = _generate(llm, params, capture=True)
    assert _generate(llm, params, capture=True).token_ids == first.token_ids
    other = _generate(llm, params, capture=True, prompt="a different, longer prompt for the model")
    assert other.token_ids == _generate(llm, params, capture=False,
                                        prompt="a different, longer prompt for the model").token_ids


def test_captured_decode_stops_at_eos_and_discards_overrun():
    params = SamplingParams(max_tokens=40, ignore_eos=True)
    tokens = _generate(_llm(), params, capture=False).token_ids
    # Stop on a token that first appears a few replays into the captured loop.
    position = next(i for i in range(5, 40) if tokens[i] not in tokens[:i])
    llm = _llm(eos=tokens[position])
    for capture in (False, True):
        output = _generate(llm, SamplingParams(max_tokens=40), capture=capture)
        assert output.token_ids == tokens[:position + 1]
        assert output.finish_reason == "stop"


def test_captured_sampling_draws_new_tokens_each_replay_and_matches_uncaptured():
    llm = _llm()
    params = SamplingParams(max_tokens=40, temperature=1.5, ignore_eos=True)
    reference = _generate(llm, params, capture=False)
    captured = _generate(llm, params, capture=True)
    assert captured.token_ids == reference.token_ids
    # A frozen seed would replay one draw; the model then settles into a short cycle.
    assert len(set(captured.token_ids)) > 8
    assert captured.token_ids != _generate(llm, SamplingParams(max_tokens=40, ignore_eos=True),
                                           capture=True).token_ids


def test_batch_rows_decode_independently_under_capture():
    llm = _llm()
    params = SamplingParams(max_tokens=16, ignore_eos=True)
    prompts = ["first prompt here", "second prompt now"]
    llm.engine.capture_decode = True
    batch = [output.outputs[0].token_ids for output in llm.generate(prompts, params)]
    single = [_generate(llm, params, capture=True, prompt=prompt).token_ids for prompt in prompts]
    assert batch == single
    assert batch[0] != batch[1]


class _RecordingSparseBackend:
    """Composition wrapper noting the top-ranked cluster of layer-0 decode steps."""

    def __init__(self):
        self._inner = AdaptiveIMIAttentionBackend(
            AdaptiveIMIConfig(min_sparse_context_length=0, retrieval_budget=0.4, cache_pages=2,
                              pages_per_cluster=1, static_prefix_tokens=1, static_suffix_tokens=1,
                              partition="sequential_rope_pairs"),
            kernels=_native_bundle(_IndexBuilder()))
        self.capabilities = self._inner.capabilities
        self.record = False
        self.selected = []

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def prepare_decode(self, session):
        self._inner.prepare_decode(session)
        if self.record:
            workspace = session.cache.cache_aware_workspace(0)
            self.selected.append(workspace.selected_clusters[:, 0].tolist())

    def forward_decode(self, query, key, value, *, layer_idx, session):
        output = self._inner.forward_decode(query, key, value, layer_idx=layer_idx, session=session)
        if self.record and layer_idx == 0:
            workspace = session.cache.cache_aware_workspace(0)
            self.selected.append(workspace.selected_clusters[:, 0].tolist())
        return output


def test_captured_sparse_decode_matches_uncaptured_across_misses_and_evictions():
    llm = _llm()
    backend = _RecordingSparseBackend()
    llm.engine.attention_backend = backend
    params = SamplingParams(max_tokens=48, ignore_eos=True)
    # One static token at each end and three 8-token clusters per sequence.
    prompts = ["abcdefghijklmnopqrstuvwxyz", "the quick brown fox jumps "]
    backend.record = True
    llm.engine.capture_decode = False
    reference = [output.outputs[0].token_ids for output in llm.generate(prompts, params)]
    backend.record = False
    # Two cache pages and a selection that keeps changing between three
    # clusters: replays must take misses, hits and evictions on device state.
    warmup = backend.selected[0]
    replayed = {tuple(row) for row in backend.selected[2:]}
    assert len(replayed) > 2 and len({cluster for row in replayed for cluster in row}) == 3
    assert any(row != warmup for row in backend.selected[2:])
    llm.engine.capture_decode = True
    captured = [output.outputs[0].token_ids for output in llm.generate(prompts, params)]
    assert captured == reference
    llm.engine.attention_backend = FullAttentionBackend(kernels=backend.kernels)
    dense = [output.outputs[0].token_ids for output in llm.generate(prompts, params)]
    assert dense != reference



def test_adapter_without_graph_decode_is_rejected_before_any_work():
    backend = FakeAttentionBackend()
    llm = LLM(model_adapter=FakeModelAdapter(), backend=backend, device="cuda")
    with pytest.raises(NotImplementedError, match="does not support captured decode"):
        llm.generate("a", SamplingParams(max_tokens=4))
    assert backend.events == []
