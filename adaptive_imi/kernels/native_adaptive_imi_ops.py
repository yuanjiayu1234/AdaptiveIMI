"""Native AdaptiveIMI CUDA extension adapter."""

from typing import Any, Optional

import torch

from . import native
from .capabilities import KernelCapabilities


class NativeAdaptiveIMIOps:
    """Wraps the custom AdaptiveIMI CUDA extensions.

    This class intentionally contains no Python replacement path. Import
    failures, missing extension symbols and kernel invocation errors are
    surfaced as runtime errors so deployment issues are visible immediately.
    """

    overwrites_step_state = True

    def __init__(
        self,
        *,
        gpu_module: Optional[Any] = None,
        copy_module: Optional[Any] = None,
    ) -> None:
        self._gpu = gpu_module or native.load_retrieval()
        self._copy = copy_module or native.load_gather()
        self.supports_direct_pages = getattr(self._copy, "supports_direct_pages", False) is True
        self._budget = native.load_hard_budget() if torch.cuda.is_available() else None
        self.capabilities = KernelCapabilities(
            name="native-adaptive-imi", supported_head_dims=(128,)
        )

    @staticmethod
    def _validate_copy_kv(*tensors: torch.Tensor) -> None:
        for tensor in tensors:
            if tensor.dtype not in (torch.float16, torch.bfloat16) or tensor.shape[-1] != 128:
                raise ValueError(
                    "native AdaptiveIMI Copy kernels require FP16/BF16 KV with head_dim=128"
                )

    @staticmethod
    def _call(module: Any, symbol: str, *args: Any, **kwargs: Any) -> Any:
        fn = getattr(module, symbol, None)
        if fn is None:
            raise RuntimeError(f"AdaptiveIMI CUDA extension symbol {symbol!r} is not available")
        try:
            return fn(*args, **kwargs)
        except Exception as exc:
            raise RuntimeError(f"AdaptiveIMI CUDA kernel {symbol} invocation failed") from exc

    def query_cluster_similarity(
        self,
        query_grouped: torch.Tensor,
        centroids: torch.Tensor,
        output: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return self._call(
            self._gpu,
            "fused_query_group_similarities",
            query_grouped,
            centroids,
            output,
        )

    def select_clusters(
        self,
        topk_indices: torch.Tensor,
        cluster_sizes: torch.Tensor,
        *,
        token_budget: int,
        padding_cluster_id: int,
        output: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self._budget is None:
            raise RuntimeError("hard-budget selection requires CUDA initialization")
        if output is None:
            output = torch.empty_like(topk_indices)
        return self._call(
            self._budget,
            "select_budget",
            topk_indices,
            cluster_sizes,
            int(token_budget),
            int(padding_cluster_id),
            output,
        )

    def recent_device(self, source_keys, source_values, target_keys, target_values,
                      counts, lengths, append):
        if self._budget is None:
            raise RuntimeError("device recent operations require CUDA initialization")
        return self._call(self._budget, "recent_device", source_keys, source_values,
                          target_keys, target_values, counts, lengths, append)

    def append_recent_inplace(self, current_keys, current_values, execution_keys, execution_values,
                              prefix_length, counts, max_prefix):
        if self._budget is None:
            raise RuntimeError("device recent operations require CUDA initialization")
        return self._call(self._budget, "append_recent_inplace", current_keys, current_values,
                          execution_keys, execution_values, prefix_length, counts, int(max_prefix))

    def select_clusters_by_budget(self, scores, sizes, mask, budgets, limits, output, scratch):
        self._call(self._budget, 'select_clusters_by_budget', scores, sizes, mask,
                   budgets, limits, output, scratch, sizes.shape[1]-1)
        return output

    def build_cache_aware_plan(self, *args: Any, **kwargs: Any) -> Any:
        return self._call(self._copy, "build_cache_aware_retrieval_plan", *args, **kwargs)

    def gather_static(self, *args: Any, use_recent_ring: bool = False, **kwargs: Any) -> None:
        self._validate_copy_kv(*args[:4])
        symbol = "gather_copy_static_prefix_and_ring" if use_recent_ring else "gather_copy_static_chunks_profile"
        self._call(self._copy, symbol, *args, **kwargs)

    def gather_selected(self, *args: Any, include_delta_pages: bool = False, **kwargs: Any) -> None:
        if not include_delta_pages:
            self._validate_copy_kv(*args[:4])
        symbol = "gather_selected_cluster_delta_pages" if include_delta_pages else "gather_copy_selected_clusters_profile"
        self._call(self._copy, symbol, *args, **kwargs)

    def gather_miss(self, *args: Any, **kwargs: Any) -> None:
        self._validate_copy_kv(*args[:4])
        self._call(self._copy, "gather_copy_miss_chunks_profile", *args, **kwargs)

    def gather_hits(self, *args: Any, **kwargs: Any) -> None:
        self._validate_copy_kv(*args[:4])
        self._call(self._copy, "gather_copy_hit_chunks_profile", *args, **kwargs)

    def route_generated_tokens(self, *args: Any, immediate_update: bool = False, **kwargs: Any) -> None:
        symbol = "route_generated_token_and_update" if immediate_update else "route_generated_chunk_assignments"
        self._call(self._gpu, symbol, *args, **kwargs)

    def pack_generated_pages(self, *args: Any, **kwargs: Any) -> None:
        self._call(self._gpu, "pack_generated_pages", *args, **kwargs)

    def publish_generated_commit(self, *args: Any, metadata_only: bool = False, **kwargs: Any) -> None:
        symbol = "publish_generated_page_metadata" if metadata_only else "publish_generated_commit"
        self._call(self._gpu, symbol, *args, **kwargs)
