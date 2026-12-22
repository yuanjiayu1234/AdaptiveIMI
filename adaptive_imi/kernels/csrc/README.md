# Native sources

`hard_budget.cu` and `batch_promotion.cu` were written for this library.

`retrieval/`, `gather/` and `index_builder/` were imported unchanged from the
AdaptiveIMI research repository (`library/AdaptiveIMI/cpp_extensions`, working
tree on top of commit `2d869e43`, Apache-2.0) on 2026-11-15. Outputs of the
similarity, index build and reorder entry points were checked bit-identical
against that repository's binaries at import time.

| Directory | Extension | Contents |
|---|---|---|
| `retrieval/` | `adaptiveimi_retrieval_v1` | query-to-centroid similarity, generated-token routing |
| `gather/` | `adaptiveimi_gather_v2` | cache-aware retrieval plan, KV gather into the execution buffer |
| `index_builder/` | `adaptiveimi_index_builder_v1` | eight-way subspace k-means, CPU KV reorder |

Changed since import: the retrieval plan kernel in `gather/gather_copy.cu`
assigns descriptor positions with a prefix sum in selection order instead of
racing atomics, so the execution-buffer layout is deterministic.

`../native.py` builds each extension on first use.
