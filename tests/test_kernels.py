"""Tests for high-performance kernel provider contracts."""

import unittest

import torch

from adaptive_imi.attention.adaptive_imi import AdaptiveIMIAttentionBackend, AdaptiveIMISession
from adaptive_imi.config.adaptive_imi import AdaptiveIMIConfig
from adaptive_imi.config.model import ModelConfig
from adaptive_imi.config.request import RequestContext
from adaptive_imi.kernels.bundle import KernelBundle
from adaptive_imi.kernels.attention_registry import AttentionOpsRegistry
from adaptive_imi.kernels.capabilities import KernelCapabilities
from adaptive_imi.kernels.provider import NativeCudaKernelProvider
from adaptive_imi.kernels.native_adaptive_imi_ops import NativeAdaptiveIMIOps
from adaptive_imi.index.builder import IndexBuildConfig
from adaptive_imi.index.layout import PrefillLayout


class _FakeOps:
    capabilities = KernelCapabilities(name="fake", requires_cuda=False)


class _FakeIndexBuilder:
    def enqueue_layer(self, *, key, value, layout, config):
        raise AssertionError("builder should not be called in this contract test")


class _FakeProvider:
    def __init__(self, bundle):
        self.bundle = bundle
        self.calls = []

    def build(
        self,
        model_config,
        request,
        *,
        dtype=None,
        require_adaptive_imi=False,
        require_index_builder=False,
    ):
        self.calls.append((require_adaptive_imi, require_index_builder))
        return self.bundle


class KernelProviderTests(unittest.TestCase):
    model_config = ModelConfig(
        model_type="fake",
        num_layers=2,
        hidden_size=8,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=4,
        vocab_size=32,
    )
    request = RequestContext(
        batch_size=2,
        input_lengths=(8, 8),
        max_model_len=32,
        max_new_tokens=4,
        device="cpu",
    )

    def test_bundle_requires_adaptive_imi_when_backend_needs_it(self):
        bundle = KernelBundle(model=_FakeOps(), attention=_FakeOps(), sampling=_FakeOps())
        with self.assertRaises(RuntimeError):
            bundle.validate_for(
                self.model_config,
                self.request,
                require_adaptive_imi=True,
            )

    def test_native_provider_accepts_injected_ops_without_loading_external_packages(self):
        provider = NativeCudaKernelProvider(
            model_ops=_FakeOps(),
            attention_ops=_FakeOps(),
            sampling_ops=_FakeOps(),
            adaptive_imi_ops=_FakeOps(),
            index_builder=_FakeIndexBuilder(),
        )

        bundle = provider.build(
            self.model_config,
            self.request,
            dtype=torch.float16,
            require_adaptive_imi=True,
        )

        self.assertIsNotNone(bundle.adaptive_imi)

    def test_attention_registry_selects_explicit_factory(self):
        registry = AttentionOpsRegistry()
        attention = _FakeOps()
        registry.register("test", lambda: attention)
        provider = NativeCudaKernelProvider(
            model_ops=_FakeOps(), sampling_ops=_FakeOps(),
            attention_kernel="test", attention_registry=registry,
        )

        bundle = provider.build(self.model_config, self.request)

        self.assertIs(bundle.attention, attention)
        self.assertEqual(registry.names(), ("fa2", "test"))

    def test_attention_registry_rejects_unavailable_or_duplicate_names(self):
        registry = AttentionOpsRegistry()
        with self.assertRaisesRegex(ValueError, "available: fa2"):
            registry.create("fa3")
        with self.assertRaisesRegex(ValueError, "already registered"):
            registry.register("fa2", _FakeOps)
        with self.assertRaisesRegex(ValueError, "non-empty"):
            registry.register(" ", _FakeOps)
        with self.assertRaisesRegex(TypeError, "callable"):
            registry.register("invalid", object())

    def test_provider_rejects_ambiguous_attention_selection(self):
        with self.assertRaisesRegex(ValueError, "not both"):
            NativeCudaKernelProvider(attention_ops=_FakeOps(), attention_kernel="fa2")

    def test_capabilities_reject_cpu_for_cuda_only_ops(self):
        bundle = KernelBundle(
            model=_FakeOps(),
            attention=_FakeOps(),
            sampling=_FakeOps(),
            adaptive_imi=_FakeOps(),
            index_builder=_FakeIndexBuilder(),
        )
        cuda_only = KernelCapabilities(name="cuda-only")
        bundle = KernelBundle(
            model=_FakeOps(),
            attention=type("CudaAttention", (), {"capabilities": cuda_only})(),
            sampling=_FakeOps(),
            adaptive_imi=_FakeOps(),
            index_builder=_FakeIndexBuilder(),
        )

        with self.assertRaises(RuntimeError):
            bundle.validate_for(self.model_config, self.request)

    def test_native_copy_rejects_unsupported_kv_layout_before_extension_call(self):
        native = NativeAdaptiveIMIOps(gpu_module=object(), copy_module=object())
        with self.assertRaisesRegex(RuntimeError, "head_dim=4"):
            native.capabilities.validate(self.model_config, device="cuda:0")
        with self.assertRaisesRegex(ValueError, "head_dim=128"):
            native.gather_miss(*[torch.zeros((1, 8, 1, 16), dtype=torch.float16)] * 4)
        with self.assertRaisesRegex(ValueError, "FP16/BF16"):
            native.gather_miss(*[torch.zeros((1, 8, 1, 128), dtype=torch.float32)] * 4)

    def test_adaptive_imi_backend_attaches_kernel_bundle_to_session(self):
        bundle = KernelBundle(
            model=_FakeOps(),
            attention=_FakeOps(),
            sampling=_FakeOps(),
            adaptive_imi=_FakeOps(),
            index_builder=_FakeIndexBuilder(),
        )
        provider = _FakeProvider(bundle)
        backend = AdaptiveIMIAttentionBackend(
            AdaptiveIMIConfig(min_sparse_context_length=0, static_prefix_tokens=1, static_suffix_tokens=2),
            kernel_provider=provider,
        )

        session = backend.create_session(self.model_config, self.request)

        self.assertIsInstance(session, AdaptiveIMISession)
        self.assertIs(session.kernels, bundle)
        self.assertEqual(provider.calls, [(True, True)])
        self.assertEqual(session.cache.batch_size, 2)


if __name__ == "__main__":
    unittest.main()
