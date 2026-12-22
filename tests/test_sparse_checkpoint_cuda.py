"""Opt-in sparse checkpoint diagnostics; timings include validation overhead."""

import json
import os
import time
import weakref

import pytest
import torch

from adaptive_imi import LLM, SamplingParams, AdaptiveIMIConfig
from adaptive_imi.attention.full import FullAttentionBackend
from adaptive_imi.attention.adaptive_imi import AdaptiveIMIAttentionBackend


def _sparse_config():
    return AdaptiveIMIConfig(min_sparse_context_length=0, retrieval_budget=0.1)


def _assert_same_until_near_tie(tokens, reference, runner_up_and_margin):
    """Two sparse runs agree until greedy sampling meets a near-tie.

    The retrieval plan kernel hands out buffer slots with atomics, so the same
    selected K/V land in an order that varies between runs. Attention then sums
    in a different order and logits differ in their last bits, which can flip
    the argmax only where the top two logits almost coincide.
    """
    assert len(tokens) == len(reference)
    for step, (got, expected) in enumerate(zip(tokens, reference)):
        if got != expected:
            runner_up, margin = runner_up_and_margin[step]
            assert got == runner_up and margin < 0.1, (
                f"step {step}: got {got}, reference {expected}, runner-up {runner_up}, margin {margin:.4f}")
            return


class CheckedSparseBackend:
    def __init__(self):
        self._inner = AdaptiveIMIAttentionBackend(_sparse_config())
        self.capabilities = self._inner.capabilities
        self.closed = False
        self.decode_calls = 0

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def forward_decode(self, query, key, value, *, layer_idx, session):
        result = self._inner.forward_decode(query, key, value, layer_idx=layer_idx, session=session)
        ws = session.cache.cache_aware_workspace(layer_idx)
        index = session.cache.layer_index(layer_idx)
        selected_tokens = index.cluster_sizes.gather(1, ws.selected_clusters.long()).sum(1)
        expected = selected_tokens + int(ws.static_length.item()) + ws.recent_length - 1
        torch.testing.assert_close(
            ws.valid_lengths.long(), expected.long(), rtol=0, atol=0,
            msg=f"layer={layer_idx}, recent={ws.recent_length}, pages={ws.buffer_pages}, "
                f"actual={ws.valid_lengths.tolist()}, expected={expected.tolist()}",
        )
        assert bool((ws.valid_lengths < ws.execution_stride).all())
        assert bool(torch.isfinite(result).all())
        assert ws.recent_length <= session.cache.max_new_tokens
        self.decode_calls += 1
        return result

    def close_session(self, session):
        self._inner.close_session(session)
        assert not session.cache._layer_indices
        assert not session.cache._cache_workspaces
        self.closed = True


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA driver is unavailable")
@pytest.mark.parametrize("target_tokens", [2048, 8192])
@pytest.mark.parametrize("topic", ["village", "records"])
def test_sparse_checkpoint_diagnostics(target_tokens, topic):
    path = os.environ.get("ADAPTIVEIMI_TEST_LLAMA_MODEL")
    if not path:
        pytest.skip("set ADAPTIVEIMI_TEST_LLAMA_MODEL")
    llm = LLM(model=path, backend=FullAttentionBackend(), dtype="auto",
              device="cuda:0", local_files_only=True)
    adapter = llm.engine.model
    original_logits = weakref.WeakMethod(adapter.final_logits)

    margins = []

    def checked_logits(hidden):
        logits = original_logits()(hidden)
        assert bool(torch.isfinite(logits).all()), "non-finite model logits"
        top = logits[0, -1].topk(2)
        margins.append((int(top.indices[1]), float(top.values[0] - top.values[1])))
        return logits

    adapter.final_logits = checked_logits
    lines = [
        (f"Record {i}: the village has {i % 17 + 1} houses beside the river. "
         if topic == "village" else
         f"Record {i}: item code {10000 + i}, category {i % 7}, quantity {i % 31}. ")
        for i in range(target_tokens)
    ]
    # Determine a bounded prompt on CPU, then use the same text for both runs.
    tokenizer = adapter.tokenizer
    low, high = 1, len(lines)
    while low < high:
        mid = (low + high + 1) // 2
        text = "".join(lines[:mid]) + "\nSummarize these records:"
        if len(tokenizer.encode(text)) <= target_tokens:
            low = mid
        else:
            high = mid - 1
    prompt = "".join(lines[:low]) + "\nSummarize these records:"
    params = SamplingParams(max_tokens=32, ignore_eos=True)
    sparse = CheckedSparseBackend()
    reports = []
    # The checks read device state after every layer, which a captured step cannot do.
    llm.engine.capture_decode = False
    for name, backend in (("full", FullAttentionBackend()), ("sparse", sparse)):
        llm.engine.attention_backend = backend
        torch.cuda.synchronize()
        baseline = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        margins.clear()
        result = llm.generate(prompt, params)[0]
        torch.cuda.synchronize()
        assert len(result.outputs[0].token_ids) == 32
        reports.append(dict(backend=name, topic=topic, prompt_tokens=len(result.prompt_token_ids),
                            runner_up_and_margin=margins[:],
                            diagnostic_seconds=time.perf_counter() - start,
                            peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                            allocated_delta_after_close=torch.cuda.memory_allocated() - baseline,
                            token_ids=result.outputs[0].token_ids, text=result.outputs[0].text))
    assert sparse.closed
    assert sparse.decode_calls == 31 * adapter.config.num_layers
    print(json.dumps(reports, ensure_ascii=False))
    # The serving path replays one captured graph per token and must agree with these runs.
    del adapter.final_logits
    llm.engine.capture_decode = True
    for report, backend in zip(reports, (FullAttentionBackend(), AdaptiveIMIAttentionBackend(
            _sparse_config()))):
        llm.engine.attention_backend = backend
        tokens = llm.generate(prompt, params)[0].outputs[0].token_ids
        if report["backend"] == "full":
            assert tokens == report["token_ids"]
        else:
            _assert_same_until_near_tie(tokens, report["token_ids"], report["runner_up_and_margin"])
    del llm, adapter
    assert original_logits() is None, "test retained the model adapter after completion"
