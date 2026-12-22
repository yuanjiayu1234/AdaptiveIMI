"""Contract tests for the prefill layout and builder metadata."""

import unittest

import torch

from adaptive_imi.config.adaptive_imi import AdaptiveIMIConfig
from adaptive_imi.index.layout import PrefillLayout
from adaptive_imi.index.native_builder import NativeGpuIMIIndexBuilder


class IndexContractTests(unittest.TestCase):
    def test_prefill_layout_uses_model_facing_bthd(self):
        key = torch.zeros((2, 16, 4, 8))
        layout = PrefillLayout.from_kv(
            key,
            static_prefix_tokens=2,
            static_suffix_tokens=2,
            token_counts=[16, 16],
        )

        self.assertEqual(layout.middle_start, 2)
        self.assertEqual(layout.middle_length, 12)

    def test_ragged_layout_is_rejected_until_builder_contract_supports_it(self):
        key = torch.zeros((2, 16, 4, 8))
        with self.assertRaisesRegex(ValueError, "equal-length"):
            PrefillLayout.from_kv(
                key,
                static_prefix_tokens=2,
                static_suffix_tokens=2,
                token_counts=[16, 12],
            )

    def test_compact_builder_metadata_reserves_padding_cluster(self):
        centroids = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)
        sizes = torch.tensor([[2, 1, 0], [3, 0, 9]], dtype=torch.int32)
        offsets = torch.tensor([[0, 2, 3, 3], [0, 3, 3, 3]], dtype=torch.int32)
        counts = torch.tensor([2, 1], dtype=torch.int32)

        full_centroids, full_sizes, full_offsets, mask = (
            NativeGpuIMIIndexBuilder._materialize_decode_metadata(
                centroids, sizes, offsets, counts
            )
        )

        self.assertEqual(full_centroids.shape, (2, 4, 4))
        self.assertEqual(full_sizes.tolist(), [[2, 1, 0, 0], [3, 0, 0, 0]])
        self.assertEqual(full_offsets.tolist(), [[0, 2, 3, 3, 3], [0, 3, 3, 3, 3]])
        self.assertEqual(mask.tolist(), [[False, False, True, True], [False, True, True, True]])
        self.assertEqual(full_centroids[:, :3].tolist(), centroids.tolist())

    def test_compact_builder_metadata_rejects_inconsistent_offsets(self):
        with self.assertRaisesRegex(ValueError, "inconsistent compact metadata"):
            NativeGpuIMIIndexBuilder._materialize_decode_metadata(
                torch.zeros((1, 2, 4)),
                torch.zeros((1, 2), dtype=torch.int32),
                torch.zeros((1, 2), dtype=torch.int32),
                torch.ones((1,), dtype=torch.int32),
            )

    def test_native_page_size_matches_compiled_gather_width(self):
        with self.assertRaisesRegex(ValueError, "page_size=8"):
            AdaptiveIMIConfig(min_sparse_context_length=0, page_size=16).validate()


if __name__ == "__main__":
    unittest.main()


def test_native_builder_call_uses_default_scan_abi():
    from types import SimpleNamespace
    calls = []
    module = SimpleNamespace(run_hybrid_8way_kmeans=lambda *args: calls.append(args))
    builder = NativeGpuIMIIndexBuilder(builder_module=module)
    builder._call_builder(1, 2)
    assert calls == [(1, 2)]
