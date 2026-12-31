"""AdaptiveIMI attention backend boundary."""

from dataclasses import dataclass, field
from typing import Any

import torch

from ..config.adaptive_imi import AdaptiveIMIConfig
from ..config.model import ModelConfig
from ..config.request import RequestContext
from ..cache.adaptive_imi import AdaptiveIMIKVCache, plan_storage
from ..cache.decode import ResidentWorkspace
from ..kernels.native_adaptive_imi_ops import NativeAdaptiveIMIOps
from ..cache.batch_promotion import BatchPromotionState
from ..index.builder import GpuIMIIndexBuilder
from ..kernels.bundle import KernelBundle
from ..kernels.provider import KernelProvider, NativeCudaKernelProvider
from ..protected.integrity import (
    reject_protected_overrides,
    seal_protected_class,
    verify_protected_integrity,
    verify_runtime_methods,
)
from .base import AttentionBackendCapabilities
from .full import FullAttentionBackend, FullAttentionSession


@dataclass
class AdaptiveIMISession:
    """Request-scoped AdaptiveIMI runtime state."""

    cache: AdaptiveIMIKVCache
    kernels: KernelBundle
    # Last prompt position's query per layer; it predicts the first decode
    # step's retrieval and warms the page cache during graph capture.
    last_prompt_query: dict = field(default_factory=dict)

    def close(self) -> None:
        self.cache.close()


def _no_mark(stage: str) -> None:
    pass


class AdaptiveIMIAttentionBackend:
    """Implements retrieval-guided sparse decode attention.

    Contains no model-specific projection code: it receives normalized Q/K/V
    tensors and delegates storage details to ``AdaptiveIMIKVCache``.
    """

    name = "adaptive_imi"
    capabilities = AttentionBackendCapabilities(graph_decode=True, chunked_prefill=True)
    # Internal diagnostic: record per-layer index build stages (no added synchronization).
    prefill_timing = False
    _PROTECTED_METHODS = (
        "create_session",
        "forward_prefill",
        "forward_prefill_chunk",
        "after_prefill_layer",
        "forward_decode",
        "decode_step",
        "after_decode_step",
        "finalize_prefill",
        "prepare_decode",
        "prepare_joint_decode",
        "_warm_cache",
        "close_session",
        "_select_with_provider",
        "_validate_session",
        "_validate_decode_qkv",
    )

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        reject_protected_overrides(
            AdaptiveIMIAttentionBackend,
            cls,
            AdaptiveIMIAttentionBackend._PROTECTED_METHODS,
        )

    def __init__(
        self,
        config: AdaptiveIMIConfig,
        *,
        kernel_provider: KernelProvider | None = None,
        kernels: KernelBundle | None = None,
        dtype: torch.dtype | None = None,
        index_builder: GpuIMIIndexBuilder | None = None,
    ) -> None:
        report = verify_protected_integrity()
        verify_runtime_methods(self)
        self.modified = report.modified
        config.validate()
        self.config = config
        from ..index.partition_cache import PartitionTensorCache
        self.partition_cache = PartitionTensorCache()
        from ..index.host_pool import PinnedOutputPool
        self.host_pool = PinnedOutputPool(config.host_pool_bytes)
        self.kernel_provider = kernel_provider or NativeCudaKernelProvider()
        self.kernels = kernels
        self.dtype = dtype
        self.index_builder = index_builder
        full_kernels = None if kernels is None else KernelBundle(
            model=kernels.model, attention=kernels.attention, sampling=kernels.sampling
        )
        self.full_backend = FullAttentionBackend(kernel_provider=self.kernel_provider,
                                                 kernels=full_kernels, dtype=dtype)

    def clear_partition_cache(self) -> None:
        """Release cached read-only partition tensor references."""
        self.partition_cache.clear()

    def clear_host_pool(self) -> int:
        """Release idle pinned storage retained across requests."""
        return self.host_pool.clear()

    def create_session(
        self,
        model_config: ModelConfig,
        request: RequestContext,
    ) -> Any:
        """Create an opaque AdaptiveIMI backend session."""
        verify_runtime_methods(self)
        request.validate()
        if len(set(request.input_lengths)) != 1:
            raise ValueError("AdaptiveIMI requires equal-length prompts")
        length = request.input_lengths[0]
        if (length < self.config.min_sparse_context_length or
                length <= self.config.static_prefix_tokens + self.config.static_suffix_tokens):
            return self.full_backend.create_session(model_config, request)
        kernels = self.kernels or self.kernel_provider.build(
            model_config,
            request,
            dtype=self.dtype,
            require_adaptive_imi=True,
            require_index_builder=self.index_builder is None,
        )
        kernels.validate_for(
            model_config,
            request,
            dtype=self.dtype,
            require_adaptive_imi=True,
            require_index_builder=self.index_builder is None,
        )
        cache = AdaptiveIMIKVCache(
            model_config,
            self.config,
            batch_size=request.batch_size,
            input_lengths=list(request.input_lengths),
            max_model_len=request.max_model_len,
            max_new_tokens=request.max_new_tokens,
            device=request.device,
            index_builder=kernels.index_builder or self.index_builder,
            host_pool=self.host_pool,
            partition_cache=self.partition_cache,
            prefill_timing=self.prefill_timing,
        )
        try:
            cache.begin_prefill(input_lengths=list(request.input_lengths))
        except Exception:
            cache.close()
            raise
        return AdaptiveIMISession(cache=cache, kernels=kernels)

    def forward_prefill(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        *,
        layer_idx: int,
        session: Any,
    ) -> torch.Tensor:
        """Use dense causal attention while building the AdaptiveIMI index.

        The index build needs only K/V, so it is submitted before attention and
        overlaps the rest of the layer.
        """
        if isinstance(session, FullAttentionSession):
            return self.full_backend.forward_prefill(query, key, value, layer_idx=layer_idx, session=session)
        self._validate_session(session)
        session.last_prompt_query[layer_idx] = query[:, -1:].clone()
        session.cache.update_prefill(layer_idx=layer_idx, key=key, value=value,
                                     token_range=(0, int(key.shape[1])))
        session.cache.finish_prefill_layer(layer_idx=layer_idx)
        return session.kernels.attention.prefill(query, key, value, causal=True)

    def forward_prefill_chunk(self, query, key, value, *, layer_idx, session, start, end, total):
        if isinstance(session, FullAttentionSession):
            return self.full_backend.forward_prefill_chunk(query, key, value, layer_idx=layer_idx,
                session=session, start=start, end=end, total=total)
        self._validate_session(session)
        if end == total:
            session.last_prompt_query[layer_idx] = query[:, -1:].clone()
        keys, values = session.cache.append_prompt_chunk(
            layer_idx=layer_idx, key=key, value=value, start=start, end=end, total=total)
        return session.kernels.attention.prefill(query, keys[:, :end], values[:, :end], causal=True)

    def after_prefill_layer(self, session) -> None:
        if not isinstance(session, FullAttentionSession):
            session.cache.after_prefill_layer()

    def forward_decode(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        *,
        layer_idx: int,
        session: Any,
    ) -> torch.Tensor:
        """Retrieve, attend and promote for one token.

        Every piece of per-token state is read and advanced on the device, so
        the engine captures this call inside its whole-step CUDA Graph.
        """
        if isinstance(session, FullAttentionSession):
            return self.full_backend.forward_decode(query, key, value, layer_idx=layer_idx, session=session)
        self._validate_session(session)
        if not session.cache.decode_prepared:
            raise RuntimeError("AdaptiveIMI decode requires prepare_decode() first")
        self._validate_decode_qkv(session, query, key, value)
        return self.decode_step(query, key, value, layer_idx=layer_idx, session=session)

    def decode_step(self, query, key, value, *, layer_idx, session, mark=_no_mark):
        """The body of ``forward_decode``, with a stage callback for profilers.

        ``mark`` receives each stage name as that stage is submitted.
        """
        adaptive = session.kernels.adaptive_imi
        if adaptive is None:
            raise RuntimeError("AdaptiveIMI decode requires native retrieval CUDA ops")
        index = session.cache.layer_index(layer_idx)
        workspace = session.cache.cache_aware_workspace(layer_idx)

        batch = int(query.shape[0])
        query_heads = int(query.shape[2])
        kv_heads = int(key.shape[2])
        group_size = query_heads // kv_heads
        query_grouped = query[:, 0].contiguous().reshape(
            batch * kv_heads,
            group_size,
            query.shape[-1],
        )
        mark("start")
        workspace.reset_step(producer_overwrites=getattr(adaptive, 'overwrites_step_state', False))

        similarities = adaptive.query_cluster_similarity(
            query_grouped,
            index.centroids,
            workspace.similarity,
        )
        if similarities is None:
            similarities = workspace.similarity
        centroid_mask = index.centroid_mask
        fused_selection = getattr(adaptive, 'select_clusters_by_budget', None)
        if fused_selection is not None:
            selected = fused_selection(similarities, index.cluster_sizes, centroid_mask,
                                       workspace.prompt_budgets, workspace.probe_limits,
                                       workspace.selected_clusters, workspace.selection_scratch)
        else:
            selected = self._select_with_provider(adaptive, similarities, index, workspace)
        padding_cluster_id = int(index.cluster_sizes.shape[1]) - 1
        mark("search")

        resident = isinstance(workspace, ResidentWorkspace)
        if resident:
            workspace.gather(adaptive, index, selected, mark)
        else:
            adaptive.build_cache_aware_plan(
                selected,
                index.cluster_offsets,
                index.cluster_sizes,
                workspace.hash_keys,
                workspace.hash_values,
                workspace.miss_offsets,
                workspace.miss_sizes,
                workspace.miss_cumsum,
                workspace.miss_cluster_cumsum,
                workspace.miss_counts,
                workspace.miss_copy_offsets,
                workspace.miss_copy_sizes,
                workspace.miss_copy_cumsum,
                workspace.miss_copy_counts,
                workspace.cluster_copy_offsets,
                workspace.cluster_copy_sizes,
                workspace.cluster_copy_cumsum,
                workspace.cluster_copy_counts,
                workspace.miss_page_keys,
                workspace.admit_starts,
                workspace.hit_offsets,
                workspace.hit_sizes,
                workspace.hit_cumsum,
                workspace.hit_counts,
                workspace.valid_lengths,
                workspace.groups,
                workspace.nprobe,
                int(index.cluster_sizes.shape[1]),
                workspace.buffer_pages,
                workspace.page_size,
                workspace.hash_size,
                padding_cluster_id,
            )
            mark("plan")

            # Shared attention scratch is overwritten only after the previous
            # layer's attention and cache promotion on this same stream.
            workspace.base.stage_prefix()
            adaptive.gather_miss(
                index.list_keys,
                workspace.execution_keys,
                index.list_values,
                workspace.execution_values,
                workspace.miss_copy_offsets,
                workspace.miss_copy_sizes,
                workspace.miss_copy_cumsum,
                workspace.miss_copy_counts,
                workspace.groups,
                int(index.list_keys.shape[2]),
                workspace.execution_stride,
                workspace.buffer_pages,
                workspace.prefix_length,
            )
            adaptive.gather_hits(
                workspace.cache_keys,
                workspace.execution_keys,
                workspace.cache_values,
                workspace.execution_values,
                workspace.miss_sizes,
                workspace.miss_cumsum,
                workspace.miss_counts,
                workspace.hit_offsets,
                workspace.hit_sizes,
                workspace.hit_cumsum,
                workspace.hit_counts,
                workspace.groups,
                workspace.cache_pages,
                workspace.execution_stride,
                workspace.buffer_pages,
                workspace.prefix_length,
            )
        workspace.valid_lengths.add_(workspace.prefix_length)
        if workspace.generated_maintenance is not None:
            workspace.generated_maintenance.gather_delta_pages(adaptive, workspace, selected)
        mark("gather")

        query_view = query_grouped.reshape(batch * kv_heads, 1, group_size, query.shape[-1])
        current_key = key[:, 0].contiguous().reshape(
            batch * kv_heads, 1, 1, key.shape[-1]
        )
        current_value = value[:, 0].contiguous().reshape(
            batch * kv_heads, 1, 1, value.shape[-1]
        )
        output = session.kernels.attention.decode(
            query=query_view,
            key=current_key,
            value=current_value,
            key_cache=workspace.execution_keys,
            value_cache=workspace.execution_values,
            cache_seqlens=workspace.valid_lengths,
        )
        mark("attention")
        # Promotion reads the execution buffer, so it follows attention and
        # precedes append_recent (which advances prefix_length in-place).
        if not resident:
            workspace.batch_promotion.promote(
                workspace, index, selected, workspace.prefix_length
            )
        mark("promotion")
        workspace.append_recent(key, value, adaptive)
        mark("append_recent")
        return output.reshape(batch, 1, query_heads, query.shape[-1])

    @staticmethod
    def _select_with_provider(adaptive, similarities, index, workspace):
        centroid_mask = index.centroid_mask
        if centroid_mask is not None:
            similarities.masked_fill_(centroid_mask, float("-inf"))
        topk_count = min(int(workspace.nprobe), int(similarities.shape[-1]))
        if topk_count <= 0:
            raise RuntimeError("AdaptiveIMI index contains no searchable clusters")
        topk_indices = torch.topk(
            similarities,
            topk_count,
            dim=-1,
            largest=True,
            sorted=True,
        ).indices.contiguous()
        padding_cluster_id = int(index.cluster_sizes.shape[1]) - 1
        selected = adaptive.select_clusters(
            topk_indices,
            index.cluster_sizes,
            token_budget=int(workspace.retrieval_budget_tokens),
            padding_cluster_id=padding_cluster_id,
            output=workspace.selected_clusters[:, :topk_count],
        )
        if selected is None:
            selected = workspace.selected_clusters[:, :topk_count]
        # Native planning scans every candidate, skips padding/empty clusters,
        # and builds its own compact descriptors. Preserve selection order for
        # cache admission without constructing a second Python-side plan.
        if selected.shape != workspace.selected_clusters.shape:
            raise ValueError("cluster selection must preserve the requested shape")

        return selected

    def finalize_prefill(self, session: Any) -> None:
        """Finish index building and publish prefill metadata."""
        if isinstance(session, FullAttentionSession):
            return self.full_backend.finalize_prefill(session)
        self._validate_session(session)
        session.cache.finalize_prefill()

    def prepare_joint_decode(self, sessions):
        from ..cache.capacity import plan_joint_pages
        sparse = []
        for session in sessions:
            if isinstance(session, FullAttentionSession):
                self.full_backend.prepare_decode(session)
            else:
                self._validate_session(session)
                sparse.append(session)
        if len(sparse) < 2:
            for session in sparse:
                self.prepare_decode(session)
            return
        devices = {s.cache.device for s in sparse}
        if len(devices) != 1:
            raise ValueError("joint cache planning requires one device per replica")
        demands = [s.cache.cache_demand() for s in sparse]

        def page_planner():
            torch.cuda.empty_cache()
            free, _ = torch.cuda.mem_get_info(sparse[0].cache.device)
            return plan_joint_pages(demands, free_bytes=free, config=self.config)

        allocations, reserved = plan_storage(
            [s.cache for s in sparse], page_planner,
            all(isinstance(s.kernels.adaptive_imi, NativeAdaptiveIMIOps) for s in sparse),
        )
        for i, session in enumerate(sparse):
            self.prepare_decode(session, allocation=allocations[i],
                                resident=None if reserved is None else reserved[i])

    def prepare_decode(self, session: Any, *, allocation=None, resident=None) -> None:
        """Allocate decode buffers and warm the page cache."""
        if isinstance(session, FullAttentionSession):
            return self.full_backend.prepare_decode(session)
        self._validate_session(session)
        if torch.device(session.cache.device).type != "cuda":
            raise ValueError("AdaptiveIMI decode requires CUDA")
        session.cache.prepare_decode(
            allocation=allocation, resident=resident,
            allow_resident=isinstance(session.kernels.adaptive_imi, NativeAdaptiveIMIOps),
            supports_direct_pages=getattr(session.kernels.adaptive_imi, "supports_direct_pages", False)
        )
        model = session.cache.model_config
        for layer in range(model.num_layers):
            workspace = session.cache.cache_aware_workspace(layer)
            if isinstance(workspace, ResidentWorkspace):
                continue
            workspace.batch_promotion = BatchPromotionState.create(
                workspace, session.cache.layer_index(layer), self.config.cache_hot_ratio)
            self._warm_cache(session, layer, workspace)
        session.last_prompt_query.clear()

    def _warm_cache(self, session, layer, workspace) -> None:
        """Run one real retrieval with the last prompt query and keep its pages.

        That query predicts most of what the first decode step selects. Only
        the warmup token's generated count is rewound, which makes its recent
        K/V invisible; the admitted pages stay resident.
        """
        query = session.last_prompt_query[layer]
        key = torch.zeros((query.shape[0], 1, session.cache.model_config.num_key_value_heads,
                           query.shape[-1]), dtype=query.dtype, device=query.device)
        base = workspace.base
        self.decode_step(query, key, key, layer_idx=layer, session=session)
        base.prefix_length.copy_(base.static_length)
        base.recent_counts.zero_()
        base.recent_length = 0

    def after_decode_step(self, session: Any) -> None:
        """Run asynchronous chunked generated-KV spill/commit outside the decode graph."""
        if isinstance(session, FullAttentionSession):
            return
        self._validate_session(session)
        if not session.cache.has_generated_maintenance:
            return
        adaptive = session.kernels.adaptive_imi
        for layer in range(session.cache.model_config.num_layers):
            workspace = session.cache.cache_aware_workspace(layer)
            maintenance = workspace.generated_maintenance
            if maintenance is not None:
                maintenance.on_decode_step(adaptive, workspace, session.cache.layer_index(layer))

    def close_session(self, session: Any) -> None:
        """Release request-scoped cache and background resources."""
        session.close()

    @staticmethod
    def _validate_session(session: Any) -> None:
        if not isinstance(session, AdaptiveIMISession):
            raise TypeError("AdaptiveIMIAttentionBackend received an incompatible session")

    @staticmethod
    def _validate_decode_qkv(
        session: AdaptiveIMISession,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> None:
        if query.ndim != 4 or key.ndim != 4 or value.ndim != 4:
            raise ValueError("AdaptiveIMI decode expects rank-4 BTHD Q/K/V tensors")
        if key.shape != value.shape or int(query.shape[1]) != 1 or int(key.shape[1]) != 1:
            raise ValueError("AdaptiveIMI decode expects one current token and matching K/V")
        model = session.cache.model_config
        if (
            int(query.shape[0]) != session.cache.batch_size
            or int(query.shape[2]) != model.num_attention_heads
            or int(key.shape[2]) != model.num_key_value_heads
            or int(query.shape[3]) != model.head_dim
            or int(key.shape[3]) != model.head_dim
        ):
            raise ValueError("AdaptiveIMI decode Q/K/V shapes do not match ModelConfig")


seal_protected_class(
    AdaptiveIMIAttentionBackend,
    AdaptiveIMIAttentionBackend._PROTECTED_METHODS,
)
