"""Contract tests for the FlashAttention full backend."""

import unittest

import torch

from adaptive_imi.attention.full import FullAttentionBackend, FullAttentionSession
from adaptive_imi.cache.full import FullKVCache
from adaptive_imi.config.model import ModelConfig
from adaptive_imi.config.request import RequestContext
from adaptive_imi.kernels.bundle import KernelBundle
from adaptive_imi.kernels.capabilities import KernelCapabilities


class _FakeAttention:
    capabilities = KernelCapabilities(name="fake-attention", requires_cuda=False)

    def __init__(self, fail_decode=False):
        self.prefill_calls = []
        self.decode_calls = []
        self.fail_decode = fail_decode

    def prefill(self, query, key, value, *, causal):
        self.prefill_calls.append((query, key, value, causal))
        return query

    def decode(self, query, key, value, key_cache, value_cache, cache_seqlens):
        self.decode_calls.append(
            (query, key, value, key_cache, value_cache, cache_seqlens.clone())
        )
        if self.fail_decode:
            raise RuntimeError("fake decode failure")
        return query


class _FakeOps:
    capabilities = KernelCapabilities(name="fake", requires_cuda=False)


class FullAttentionTests(unittest.TestCase):
    model_config = ModelConfig(
        model_type="fake",
        num_layers=1,
        hidden_size=8,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=4,
        vocab_size=32,
    )
    request = RequestContext(
        batch_size=1,
        input_lengths=(3,),
        max_model_len=8,
        max_new_tokens=4,
        device="cpu",
    )

    def _bundle(self, attention):
        return KernelBundle(
            model=_FakeOps(),
            attention=attention,
            sampling=_FakeOps(),
        )

    def test_prefill_and_decode_use_transactional_cache_lengths(self):
        attention = _FakeAttention()
        backend = FullAttentionBackend(kernels=self._bundle(attention))
        session = backend.create_session(self.model_config, self.request)

        query = torch.zeros((1, 3, 2, 4))
        key = torch.ones((1, 3, 1, 4))
        value = torch.full_like(key, 2)
        backend.forward_prefill(query, key, value, layer_idx=0, session=session)
        backend.finalize_prefill(session)
        backend.prepare_decode(session)

        current_key = torch.ones((1, 1, 1, 4))
        current_value = torch.full_like(current_key, 3)
        backend.forward_decode(
            torch.zeros((1, 1, 2, 4)),
            current_key,
            current_value,
            layer_idx=0,
            session=session,
        )

        self.assertEqual(session.cache.lengths.tolist(), [4])
        self.assertEqual(attention.decode_calls[0][-1].tolist(), [3])
        self.assertEqual(tuple(attention.decode_calls[0][3].shape), (1, 8, 1, 4))

    def test_decode_failure_does_not_advance_length(self):
        attention = _FakeAttention(fail_decode=True)
        backend = FullAttentionBackend(kernels=self._bundle(attention))
        session = backend.create_session(self.model_config, self.request)
        backend.forward_prefill(
            torch.zeros((1, 3, 2, 4)),
            torch.zeros((1, 3, 1, 4)),
            torch.zeros((1, 3, 1, 4)),
            layer_idx=0,
            session=session,
        )
        backend.prepare_decode(session)

        with self.assertRaises(RuntimeError):
            backend.forward_decode(
                torch.zeros((1, 1, 2, 4)),
                torch.zeros((1, 1, 1, 4)),
                torch.zeros((1, 1, 1, 4)),
                layer_idx=0,
                session=session,
            )
        self.assertEqual(session.cache.lengths.tolist(), [3])

    def test_ragged_full_prefill_is_rejected_explicitly(self):
        request = RequestContext(
            batch_size=2,
            input_lengths=(3, 4),
            max_model_len=8,
            max_new_tokens=2,
            device="cpu",
        )
        cache = FullKVCache(self.model_config, request)
        with self.assertRaisesRegex(ValueError, "equal prompt lengths"):
            cache.begin_prefill(input_lengths=[3, 4])

    def test_multilayer_decode_advances_each_layer_once_per_token(self):
        model_config = ModelConfig(
            model_type="fake",
            num_layers=2,
            hidden_size=8,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=4,
            vocab_size=32,
        )
        attention = _FakeAttention()
        backend = FullAttentionBackend(kernels=self._bundle(attention))
        session = backend.create_session(model_config, self.request)
        query = torch.zeros((1, 3, 2, 4))
        key = torch.ones((1, 3, 1, 4))
        for layer_idx in range(2):
            backend.forward_prefill(query, key, key, layer_idx=layer_idx, session=session)
        backend.prepare_decode(session)

        for _ in range(2):
            for layer_idx in range(2):
                backend.forward_decode(
                    query[:, :1], key[:, :1], key[:, :1],
                    layer_idx=layer_idx, session=session,
                )

        self.assertEqual([call[-1].tolist() for call in attention.decode_calls],
                         [[3], [3], [4], [4]])
        self.assertEqual(session.cache.lengths_for_layer(0).tolist(), [5])
        self.assertEqual(session.cache.lengths_for_layer(1).tolist(), [5])
        backend.close_session(session)
        with self.assertRaisesRegex(RuntimeError, "closed"):
            session.cache.lengths_for_layer(0)

    def test_failed_layer_does_not_advance_and_capacity_is_checked_per_layer(self):
        model_config = ModelConfig(
            model_type="fake", num_layers=2, hidden_size=8,
            num_attention_heads=2, num_key_value_heads=1, head_dim=4,
            vocab_size=32,
        )
        request = RequestContext(
            batch_size=1, input_lengths=(3,), max_model_len=4,
            max_new_tokens=1, device="cpu",
        )
        attention = _FakeAttention()
        backend = FullAttentionBackend(kernels=self._bundle(attention))
        session = backend.create_session(model_config, request)
        query = torch.zeros((1, 3, 2, 4))
        key = torch.ones((1, 3, 1, 4))
        for layer_idx in range(2):
            backend.forward_prefill(query, key, key, layer_idx=layer_idx, session=session)
        backend.prepare_decode(session)

        backend.forward_decode(query[:, :1], key[:, :1], key[:, :1],
                               layer_idx=0, session=session)
        attention.fail_decode = True
        with self.assertRaisesRegex(RuntimeError, "fake decode failure"):
            backend.forward_decode(query[:, :1], key[:, :1], key[:, :1],
                                   layer_idx=1, session=session)
        self.assertEqual(session.cache.lengths_for_layer(0).tolist(), [4])
        self.assertEqual(session.cache.lengths_for_layer(1).tolist(), [3])

        attention.fail_decode = False
        backend.forward_decode(query[:, :1], key[:, :1], key[:, :1],
                               layer_idx=1, session=session)
        self.assertEqual(attention.decode_calls[-1][-1].tolist(), [3])
        for layer_idx in range(2):
            with self.assertRaisesRegex(RuntimeError, "exceed max_model_len"):
                backend.forward_decode(query[:, :1], key[:, :1], key[:, :1],
                                       layer_idx=layer_idx, session=session)


if __name__ == "__main__":
    unittest.main()
