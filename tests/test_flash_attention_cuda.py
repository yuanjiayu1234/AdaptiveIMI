"""Real FlashAttention operations compared with independent PyTorch SDPA."""

import pytest
import torch
import torch.nn.functional as F

from adaptive_imi.kernels.attention_registry import AttentionOpsRegistry


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA driver is unavailable")
def test_flash_attention_prefill_and_multistep_decode_match_sdpa():
    torch.manual_seed(19)
    ops = AttentionOpsRegistry().create("fa2")
    query = torch.randn((2, 9, 4, 128), device="cuda:0", dtype=torch.float16)
    key = torch.randn((2, 9, 2, 128), device="cuda:0", dtype=torch.float16)
    value = torch.randn_like(key)

    prefill_output = ops.prefill(query, key, value, causal=True)
    expected_prefill = F.scaled_dot_product_attention(
        query.transpose(1, 2),
        key.transpose(1, 2).repeat_interleave(2, dim=1),
        value.transpose(1, 2).repeat_interleave(2, dim=1),
        is_causal=True,
    ).transpose(1, 2)
    torch.testing.assert_close(prefill_output, expected_prefill, atol=2e-2, rtol=2e-2)

    key_cache = torch.empty((2, 12, 2, 128), device="cuda:0", dtype=torch.float16)
    value_cache = torch.empty_like(key_cache)
    key_cache[:, :9].copy_(key)
    value_cache[:, :9].copy_(value)
    lengths = torch.full((2,), 9, device="cuda:0", dtype=torch.int32)
    history_keys = [key]
    history_values = [value]

    for _ in range(2):
        current_query = torch.randn((2, 1, 4, 128), device="cuda:0", dtype=torch.float16)
        current_key = torch.randn((2, 1, 2, 128), device="cuda:0", dtype=torch.float16)
        current_value = torch.randn_like(current_key)
        output = ops.decode(
            current_query, current_key, current_value,
            key_cache, value_cache, lengths,
        )
        history_keys.append(current_key)
        history_values.append(current_value)
        expected = F.scaled_dot_product_attention(
            current_query.transpose(1, 2),
            torch.cat(history_keys, dim=1).transpose(1, 2).repeat_interleave(2, dim=1),
            torch.cat(history_values, dim=1).transpose(1, 2).repeat_interleave(2, dim=1),
            is_causal=False,
        ).transpose(1, 2)
        torch.testing.assert_close(output, expected, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(key_cache[:, lengths[0].item()], current_key[:, 0])
        torch.testing.assert_close(value_cache[:, lengths[0].item()], current_value[:, 0])
        lengths.add_(1)
