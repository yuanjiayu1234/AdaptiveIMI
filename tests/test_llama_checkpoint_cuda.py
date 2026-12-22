"""Opt-in real checkpoint generation comparison against the loaded model."""

import os
import weakref

import pytest
import torch

from adaptive_imi import LLM, SamplingParams
from adaptive_imi.attention.full import FullAttentionBackend
from adaptive_imi.attention.adaptive_imi import AdaptiveIMIAttentionBackend
from adaptive_imi import AdaptiveIMIConfig


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA driver is unavailable")
def test_llama_checkpoint_full_attention_matches_reference_greedy_tokens():
    model_path = os.environ.get("ADAPTIVEIMI_TEST_LLAMA_MODEL")
    if not model_path:
        pytest.skip("set ADAPTIVEIMI_TEST_LLAMA_MODEL to run the real checkpoint test")

    llm = LLM(
        model=model_path,
        backend=FullAttentionBackend(),
        dtype="auto",
        device="cuda:0",
        local_files_only=True,
    )
    prompt = "The capital of France is"
    adapter = llm.engine.model
    with torch.inference_mode():
        prompt_ids = adapter.encode([prompt])
        first = adapter.model(prompt_ids, use_cache=False).logits[:, -1:].argmax(dim=-1)
        second = adapter.model(
            torch.cat((prompt_ids, first), dim=1), use_cache=False
        ).logits[:, -1:].argmax(dim=-1)
        output = llm.generate(prompt, SamplingParams(max_tokens=2, ignore_eos=True))

    assert output[0].outputs[0].token_ids == [first.item(), second.item()]
    assert output[0].prompt_token_ids == prompt_ids[0].tolist()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA driver is unavailable")
def test_llama_checkpoint_adaptive_full_budget_matches_full_attention():
    model_path = os.environ.get("ADAPTIVEIMI_TEST_LLAMA_MODEL")
    if not model_path:
        pytest.skip("set ADAPTIVEIMI_TEST_LLAMA_MODEL")
    llm = LLM(model=model_path, backend=FullAttentionBackend(), dtype="auto",
              device="cuda:0", local_files_only=True)
    adapter = llm.engine.model
    prompt = "The river flows past the village. " * 32 + "Describe the village:"
    params = SamplingParams(max_tokens=4, ignore_eos=True)
    captured = []
    original_logits = weakref.WeakMethod(adapter.final_logits)

    def capture(hidden):
        logits = original_logits()(hidden)
        captured.append(logits.detach().float().cpu())
        return logits

    adapter.final_logits = capture
    # Copying logits to the host at every step is not possible inside a captured step.
    llm.engine.capture_decode = False
    reference = llm.generate(prompt, params)
    full_logits = captured[:]
    captured.clear()
    # Reserve a page per prompt token for the full-budget correctness test:
    # highly fragmented clusters must not be dropped by descriptor capacity.
    prompt_length = len(reference[0].prompt_token_ids)
    sparse = AdaptiveIMIAttentionBackend(
        AdaptiveIMIConfig(min_sparse_context_length=0, retrieval_budget=1.0, partition="sequential_rope_pairs",
                          buffer_cluster_num=prompt_length),
    )
    llm.engine.attention_backend = sparse
    actual = llm.generate(prompt, params)
    assert len(captured) == len(full_logits) == 4
    for step, (got, expected) in enumerate(zip(captured, full_logits)):
        print(f"step={step}, max_logit_error={(got - expected).abs().max().item():.6f}")
        torch.testing.assert_close(got, expected, atol=0.15, rtol=0.02)
    assert actual[0].outputs[0].token_ids == reference[0].outputs[0].token_ids
    # The serving path replays one captured graph per token and must produce the same tokens.
    del adapter.final_logits
    llm.engine.capture_decode = True
    for backend in (FullAttentionBackend(), sparse):
        llm.engine.attention_backend = backend
        assert llm.generate(prompt, params)[0].outputs[0].token_ids == reference[0].outputs[0].token_ids
