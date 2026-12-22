"""Llama adapter computation compared with a small reference model."""

import torch
import torch.nn.functional as F
import pytest

from adaptive_imi.kernels.attention_registry import AttentionOpsRegistry
from adaptive_imi.models.llama import LlamaModelAdapter
from adaptive_imi.models.registry import ModelRegistry
from adaptive_imi import LLM, SamplingParams
from tests.fakes import FakeAttentionBackend


def test_llama_adapter_prefill_matches_reference():
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(23)
    config = LlamaConfig(
        vocab_size=64, hidden_size=256, intermediate_size=512,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        max_position_embeddings=128, attention_dropout=0.0,
    )
    config._attn_implementation = "sdpa"
    model = LlamaForCausalLM(config).eval()
    adapter = LlamaModelAdapter(model)
    input_ids = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]])
    positions = torch.arange(input_ids.shape[1]).view(1, -1).expand(2, -1)
    observed = []

    def attention(query, key, value, *, layer_idx, prefill):
        observed.append((layer_idx, prefill, query.shape, key.shape, value.shape))
        return F.scaled_dot_product_attention(
            query.transpose(1, 2),
            key.transpose(1, 2).repeat_interleave(2, dim=1),
            value.transpose(1, 2).repeat_interleave(2, dim=1),
            is_causal=True,
        ).transpose(1, 2)

    with torch.inference_mode():
        hidden = adapter.embed(input_ids)
        for layer_idx in range(adapter.config.num_layers):
            hidden = adapter.layer_forward(
                layer_idx, hidden, positions, attention, prefill=True
            )
        logits = adapter.final_logits(hidden)
        reference = model(input_ids, use_cache=False).logits[:, -1:].float()

    torch.testing.assert_close(logits, reference, atol=1e-5, rtol=1e-5)
    assert observed == [
        (layer_idx, True, (2, 4, 4, 64), (2, 4, 2, 64), (2, 4, 2, 64))
        for layer_idx in range(2)
    ]


def test_llama_adapter_multistep_decode_matches_reference():
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(29)
    config = LlamaConfig(
        vocab_size=64, hidden_size=256, intermediate_size=512,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        max_position_embeddings=128, attention_dropout=0.0,
    )
    config._attn_implementation = "sdpa"
    model = LlamaForCausalLM(config).eval()
    adapter = LlamaModelAdapter(model)
    prompt = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]])
    caches = [None] * config.num_hidden_layers

    def attention(query, key, value, *, layer_idx, prefill):
        previous = caches[layer_idx]
        all_keys = key if previous is None else torch.cat((previous[0], key), dim=1)
        all_values = value if previous is None else torch.cat((previous[1], value), dim=1)
        caches[layer_idx] = (all_keys, all_values)
        return F.scaled_dot_product_attention(
            query.transpose(1, 2),
            all_keys.transpose(1, 2).repeat_interleave(2, dim=1),
            all_values.transpose(1, 2).repeat_interleave(2, dim=1),
            is_causal=prefill,
        ).transpose(1, 2)

    with torch.inference_mode():
        for step in range(3):
            ids = prompt if step == 0 else torch.tensor([[8 + step], [9 + step]])
            position = torch.arange(4).view(1, -1).expand(2, -1) if step == 0 else torch.full((2, 1), 3 + step)
            hidden = adapter.embed(ids)
            for layer_idx in range(adapter.config.num_layers):
                hidden = adapter.layer_forward(
                    layer_idx, hidden, position, attention, prefill=step == 0
                )
            logits = adapter.final_logits(hidden)
            if step == 0:
                history = ids
            else:
                history = torch.cat((history, ids), dim=1)
            reference = model(history, use_cache=False).logits[:, -1:].float()
            torch.testing.assert_close(logits, reference, atol=2e-5, rtol=2e-5)
            assert all(cache[0].shape[1] == history.shape[1] for cache in caches)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA driver is unavailable")
def test_llama_adapter_with_fa2_matches_reference_logits():
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(31)
    config = LlamaConfig(
        vocab_size=64, hidden_size=256, intermediate_size=512,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        max_position_embeddings=128, attention_dropout=0.0,
    )
    config._attn_implementation = "sdpa"
    model = LlamaForCausalLM(config).eval().to(device="cuda:0", dtype=torch.float16)
    adapter = LlamaModelAdapter(model)
    ops = AttentionOpsRegistry().create("fa2")
    key_caches = [torch.empty((2, 8, 2, 64), device="cuda:0", dtype=torch.float16) for _ in range(2)]
    value_caches = [torch.empty_like(cache) for cache in key_caches]
    cache_lengths = [torch.zeros((2,), device="cuda:0", dtype=torch.int32) for _ in range(2)]

    def attention(query, key, value, *, layer_idx, prefill):
        if prefill:
            key_caches[layer_idx][:, :key.shape[1]].copy_(key)
            value_caches[layer_idx][:, :value.shape[1]].copy_(value)
            cache_lengths[layer_idx].fill_(key.shape[1])
            return ops.prefill(query, key, value, causal=True)
        output = ops.decode(
            query, key, value, key_caches[layer_idx],
            value_caches[layer_idx], cache_lengths[layer_idx],
        )
        cache_lengths[layer_idx].add_(1)
        return output

    prompt = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]], device="cuda:0")
    with torch.inference_mode():
        history = prompt
        for step in range(3):
            ids = prompt if step == 0 else torch.tensor(
                [[8 + step], [9 + step]], device="cuda:0"
            )
            if step:
                history = torch.cat((history, ids), dim=1)
            positions = (
                torch.arange(4, device="cuda:0").view(1, -1).expand(2, -1)
                if step == 0 else torch.full((2, 1), 3 + step, device="cuda:0")
            )
            hidden = adapter.embed(ids)
            for layer_idx in range(2):
                hidden = adapter.layer_forward(
                    layer_idx, hidden, positions, attention, prefill=step == 0
                )
            logits = adapter.final_logits(hidden)
            reference = model(history, use_cache=False).logits[:, -1:].float()
            torch.testing.assert_close(logits, reference, atol=2e-2, rtol=2e-2)


def test_llama_checkpoint_loading_and_public_api(tmp_path):
    from transformers import LlamaConfig, LlamaForCausalLM

    class Tokenizer:
        def encode(self, text, add_special_tokens=True):
            return [1, 2, 3]

        def batch_decode(self, token_ids, skip_special_tokens=True):
            return ["tokens" for _ in token_ids]

    class CheckingBackend(FakeAttentionBackend):
        def forward_prefill(self, query, key, value, *, layer_idx, session):
            assert not torch.is_grad_enabled()
            return super().forward_prefill(
                query, key, value, layer_idx=layer_idx, session=session
            )

    torch.manual_seed(37)
    config = LlamaConfig(
        vocab_size=64, hidden_size=128, intermediate_size=256,
        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
        max_position_embeddings=64,
    )
    model = LlamaForCausalLM(config).eval()
    model.save_pretrained(tmp_path, safe_serialization=True)
    tokenizer = Tokenizer()
    adapter = ModelRegistry.from_pretrained(
        str(tmp_path), tokenizer=tokenizer, dtype="auto", device="cpu",
        local_files_only=True,
    )

    assert isinstance(adapter, LlamaModelAdapter)
    with torch.inference_mode():
        ids = torch.tensor([[1, 2, 3]])
        hidden = adapter.embed(ids)
        expected = model.model.embed_tokens(ids)
        torch.testing.assert_close(hidden, expected)

    output = LLM(
        model=str(tmp_path), tokenizer=tokenizer, backend=CheckingBackend(),
        dtype="auto", device="cpu", max_model_len=8,
        local_files_only=True,
    ).generate("prompt", SamplingParams(max_tokens=2))
    assert len(output[0].outputs[0].token_ids) == 2
    assert output[0].outputs[0].text == "tokens"
