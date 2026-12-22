"""Tests for static retrieval-plan construction."""

import unittest

import torch

from adaptive_imi.cache.decode import build_static_retrieval_plan


class AdaptiveDecodeTests(unittest.TestCase):
    def test_static_plan_compacts_padding_and_empty_clusters(self):
        selected = torch.tensor([[2, 0, 1, 2]], dtype=torch.int64)
        sizes = torch.tensor([[3, 0, 2]], dtype=torch.int32)
        offsets = torch.tensor([[0, 3, 3, 5]], dtype=torch.int32)

        plan = build_static_retrieval_plan(
            selected,
            offsets,
            sizes,
            padding_cluster_id=2,
        )

        self.assertEqual(plan.selected_clusters.tolist(), [[0, 2, 2, 2]])
        self.assertEqual(plan.source_offsets.tolist(), [[0, 3, 3, 3]])
        self.assertEqual(plan.copy_sizes.tolist(), [[3, 0, 0, 0]])
        self.assertEqual(plan.destination_offsets.tolist(), [[0, 3, 3, 3]])
        self.assertEqual(plan.copy_counts.tolist(), [1])


if __name__ == "__main__":
    unittest.main()
