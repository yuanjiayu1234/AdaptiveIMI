"""Contract tests for the initial library skeleton."""

import unittest

import torch

from adaptive_imi import LLM, SamplingParams
from adaptive_imi.config.adaptive_imi import AdaptiveIMIConfig
from adaptive_imi.config.request import RequestContext
from adaptive_imi.engine.engine import InferenceEngine

from tests.fakes import FakeAttentionBackend, FakeModelAdapter


class RequestContextTests(unittest.TestCase):
    def test_context_preserves_per_sequence_lengths(self):
        context = RequestContext(
            batch_size=2,
            input_lengths=(128, 256),
            max_model_len=1024,
            max_new_tokens=64,
            device="cpu",
        )
        context.validate()
        self.assertEqual(context.batch_size, 2)
        self.assertEqual(context.input_lengths, (128, 256))

    def test_invalid_request_context_is_rejected(self):
        with self.assertRaises(ValueError):
            RequestContext(
                batch_size=2,
                input_lengths=(128,),
                max_model_len=1024,
                max_new_tokens=64,
                device="cpu",
            ).validate()

        with self.assertRaises(ValueError):
            RequestContext(
                batch_size=1,
                input_lengths=(1000,),
                max_model_len=1024,
                max_new_tokens=64,
                device="cpu",
            ).validate()

    def test_public_config_validation_rejects_invalid_values(self):
        with self.assertRaises(ValueError):
            SamplingParams(max_tokens=0).validate()
        with self.assertRaises(ValueError):
            SamplingParams(top_p=0).validate()
        with self.assertRaises(ValueError):
            AdaptiveIMIConfig(min_sparse_context_length=0, retrieval_budget=0).validate()
        with self.assertRaises(ValueError):
            AdaptiveIMIConfig(min_sparse_context_length=0, partition="learned").validate()


class AttentionBoundaryTests(unittest.TestCase):
    def setUp(self):
        self.model = FakeModelAdapter()
        self.backend = FakeAttentionBackend()
        self.engine = InferenceEngine(
            self.model,
            self.backend,
            tokenizer=None,
            max_model_len=1024,
            device="cpu",
        )

    def test_model_calls_backend_through_attention_callback(self):
        session = self.engine._create_session(
            batch_size=2,
            input_lengths=[128, 256],
            max_new_tokens=8,
        )
        attention = self.engine._make_attention_op(session)
        hidden = torch.zeros((2, 1, self.model.config.hidden_size))
        positions = torch.zeros((2, 1), dtype=torch.long)

        output = self.model.layer_forward(
            1,
            hidden,
            positions,
            attention,
            prefill=True,
        )

        self.assertEqual(tuple(output.shape), tuple(hidden.shape))
        self.assertIn(("create_session", 2), self.backend.events)
        self.assertIn(("forward_prefill", 1), self.backend.events)

    def test_decode_callback_passes_current_qkv(self):
        session = self.engine._create_session(
            batch_size=1,
            input_lengths=[128],
            max_new_tokens=8,
        )
        attention = self.engine._make_attention_op(session)
        q = torch.zeros((1, 1, 2, 4))
        k = torch.ones_like(q)
        v = torch.full_like(q, 2.0)

        output = attention(q, k, v, layer_idx=0, prefill=False)

        self.assertTrue(torch.equal(output, q))
        self.assertIn(("forward_decode", 0), self.backend.events)

    def test_backend_session_lifecycle_is_explicit(self):
        session = self.engine._create_session(
            batch_size=1,
            input_lengths=[128],
            max_new_tokens=8,
        )
        self.backend.finalize_prefill(session)
        self.backend.prepare_decode(session)
        self.backend.close_session(session)

        self.assertEqual(
            [event[0] for event in self.backend.events],
            [
                "create_session",
                "finalize_prefill",
                "prepare_decode",
                "close_session",
            ],
        )

    def test_llm_runs_minimal_end_to_end_generation(self):
        llm = LLM(
            model_adapter=self.model,
            backend=self.backend,
            tokenizer=None,
            max_model_len=1024,
            device="cpu",
        )

        outputs = llm.generate(
            ["first prompt", "second prompt"],
            SamplingParams(max_tokens=3),
        )

        self.assertEqual(len(outputs), 2)
        self.assertEqual(outputs[0].prompt, "first prompt")
        self.assertEqual(outputs[1].prompt, "second prompt")
        self.assertEqual(outputs[0].outputs[0].token_ids, [0, 0, 0])
        self.assertEqual(outputs[1].outputs[0].token_ids, [0, 0, 0])
        self.assertEqual(outputs[0].outputs[0].finish_reason, "length")
        self.assertEqual(self.backend.events[0], ("create_session", 2))
        self.assertIn(("finalize_prefill", None), self.backend.events)
        self.assertIn(("prepare_decode", None), self.backend.events)
        self.assertEqual(self.backend.events[-1], ("close_session", None))

        prefill_calls = [event for event in self.backend.events if event[0] == "forward_prefill"]
        decode_calls = [event for event in self.backend.events if event[0] == "forward_decode"]
        self.assertEqual(len(prefill_calls), self.model.config.num_layers)
        self.assertEqual(len(decode_calls), (3 - 1) * self.model.config.num_layers)

    def test_generation_keeps_token_order_across_batch(self):
        class CountingModel(FakeModelAdapter):
            def __init__(self):
                self.sample_count = 0
                self.decoded_ids = None

            def sample(self, logits, sampling_params):
                self.sample_count += 1
                return torch.tensor(
                    [[self.sample_count + row * 10] for row in range(logits.shape[0])],
                    dtype=torch.long,
                )

            def decode(self, token_ids):
                self.decoded_ids = token_ids.clone()
                return [""] * token_ids.shape[0]

        model = CountingModel()
        outputs = LLM(
            model_adapter=model, backend=FakeAttentionBackend(),
            max_model_len=1024, device="cpu",
        ).generate(["first", "second"], SamplingParams(max_tokens=3))

        self.assertEqual(outputs[0].outputs[0].token_ids, [1, 2, 3])
        self.assertEqual(outputs[1].outputs[0].token_ids, [11, 12, 13])
        self.assertEqual(model.decoded_ids.tolist(), [[1, 2, 3], [11, 12, 13]])

    def test_one_token_generation_skips_decode(self):
        backend = FakeAttentionBackend()
        output = LLM(
            model_adapter=FakeModelAdapter(), backend=backend,
            max_model_len=1024, device="cpu",
        ).generate("short prompt", SamplingParams(max_tokens=1))

        self.assertEqual(output[0].outputs[0].token_ids, [0])
        self.assertFalse(any(event[0] == "forward_decode" for event in backend.events))


if __name__ == "__main__":
    unittest.main()
