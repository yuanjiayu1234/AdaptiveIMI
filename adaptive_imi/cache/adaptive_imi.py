"""Request-owned prompt KV storage and background index pipeline."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import logging
from contextlib import nullcontext
from typing import Any
from time import perf_counter

import torch

from ..config.adaptive_imi import AdaptiveIMIConfig
from ..config.model import ModelConfig
from ..index.builder import GpuIMIIndexBuilder, IndexBuildConfig
from ..index.layout import PrefillLayout
from ..index.metadata import LayerIndex
from ..index.staging import RawKVStaging
from ..index.partition_cache import PartitionTensorCache
from ..index.host_pool import PinnedOutputPool, RequestOutputLeases
from ..index.partition import (
    build_sequential_rope_partition,
    load_partition_spec,
)
from .capacity import CacheDemand, CachePlan, plan_cache_pages, resident_fits, tensor_bytes
from .decode import CacheAwareWorkspace, DecodeWorkspace, ResidentWorkspace
from .generated_maintenance import GeneratedMaintenanceState, compute_delta_budget
from .prefill_pipeline import PrefillPipeline
from ..index.lifecycle import PromptLayerPhase
from ..index.prompt_store import PromptLayerStore
from ..protected.integrity import (
    reject_protected_overrides,
    seal_protected_class,
    verify_runtime_methods,
)

logger = logging.getLogger(__name__)


def plan_storage(caches, page_planner, allow_resident):
    """Reserve the entire replica before publishing or uploading any layer."""
    allocations = page_planner()
    config = caches[0].imi_config
    if not allow_resident or config.cache_pages is not None or config.cache_memory_bytes is not None:
        return allocations, None
    sources = [[(ix.list_keys, ix.list_values) for ix in c._layer_indices] for c in caches]
    sizes = [tensor_bytes(t) for layers in sources for pair in layers for t in pair]
    if not resident_fits(allocations, sizes):
        return allocations, None
    device = caches[0].device
    fixed = sum(plan.fixed_bytes for plan, _ in allocations)
    try:
        buffers = [[tuple(torch.empty_like(t, device=device) for t in pair)
                    for pair in layers] for layers in sources]
        if torch.cuda.mem_get_info(device)[0] >= fixed + config.cache_reserve_bytes:
            return allocations, buffers
        del buffers
    except torch.cuda.OutOfMemoryError:
        # Leave the exception scope before freeing cached allocator segments.
        pass
    torch.cuda.empty_cache()
    logger.info("Resident reservation failed, retaining paged offload")
    # Another process may have claimed memory since the original snapshot.
    return page_planner(), None


def _direct_table_fits(index: LayerIndex, page_size: int, width: int) -> bool:
    """Check all rows once before warmup. Never grow the planned slot table.

    A cluster starts at c + floor(offset[c] / 8). Nonoverlap and the extra
    position per cluster leave room for its partial last page. Empty padding
    needs no entry. Offsets of the prompt index stay fixed throughout decode.
    """
    sizes, offsets = index.cluster_sizes, index.cluster_offsets
    if (page_size != 8 or width <= 0 or sizes.dtype != torch.int32
            or offsets.dtype != torch.int32 or sizes.device != offsets.device
            or not sizes.is_contiguous() or not offsets.is_contiguous()
            or sizes.ndim != 2 or offsets.shape != (sizes.size(0), sizes.size(1) + 1)):
        return False
    start = offsets[:, :-1].long()
    end = start + sizes
    columns = torch.arange(sizes.size(1), device=sizes.device)
    limit = columns + start // 8 + (sizes.long() + 7) // 8
    return bool(((start >= 0) & (sizes >= 0) & (end <= offsets[:, 1:]) &
                 ((sizes == 0) | (limit <= width))).all())


class AdaptiveIMIKVCache:
    """Owns all request-scoped state specific to AdaptiveIMI."""

    _PROTECTED_METHODS = (
        "begin_prefill",
        "update_prefill",
        "append_prompt_chunk",
        "submit_prompt_layer",
        "update_decode",
        "prepare_decode",
        "cache_demand",
        "finalize_prefill",
        "close",
    )

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        reject_protected_overrides(
            AdaptiveIMIKVCache,
            cls,
            AdaptiveIMIKVCache._PROTECTED_METHODS,
        )

    def __init__(
        self,
        model_config: ModelConfig,
        imi_config: AdaptiveIMIConfig,
        *,
        batch_size: int,
        input_lengths: list[int],
        max_model_len: int,
        max_new_tokens: int,
        device: str,
        host_pool: PinnedOutputPool,
        partition_cache: PartitionTensorCache,
        index_builder: GpuIMIIndexBuilder | None = None,
        prefill_timing: bool = False,
    ) -> None:
        verify_runtime_methods(self)
        # Prompt storage:
        # - steady prefix/suffix KV on device
        # - middle KV in cluster/list layout, usually pinned host memory
        #
        # Index metadata:
        # - cluster sizes and offsets
        # - full-dimensional centroids and validity masks
        #
        # Decode state:
        # - compact execution buffers
        # - GPU hot/cold page cache
        #
        # Generated-token state:
        # - recent ring
        # - in-flight spill chunks
        # - committed generated pages
        # - effective cluster counts
        #
        # Batch rule:
        # - all tensors retain a leading batch dimension
        # - prompt lengths and generated lengths are tracked per sequence
        # - no mutable state is shared between independent sessions
        #
        self.model_config = model_config
        self.imi_config = imi_config
        self.batch_size = int(batch_size)
        self.input_lengths = [int(value) for value in input_lengths]
        self.max_model_len = int(max_model_len)
        self.max_new_tokens = int(max_new_tokens)
        self.device = str(device)
        self.index_builder = index_builder
        self._partition_cache = partition_cache
        self._output_leases = RequestOutputLeases(host_pool, device)
        self._layer_indices: list[LayerIndex | None] = [None] * model_config.num_layers
        self._pending_keys: list[torch.Tensor | None] = [None] * model_config.num_layers
        self._pending_values: list[torch.Tensor | None] = [None] * model_config.num_layers
        self._static_keys: list[torch.Tensor | None] = [None] * model_config.num_layers
        self._static_values: list[torch.Tensor | None] = [None] * model_config.num_layers
        self._decode_workspaces: list[DecodeWorkspace | None] = [None] * model_config.num_layers
        self._cache_workspaces: list[CacheAwareWorkspace | ResidentWorkspace | None] = [None] * model_config.num_layers
        self._prefill_started = False
        self._prefill_finalized = False
        self._decode_prepared = False
        self._closed = False
        self._sequence_length: int | None = None
        self.cache_plan: CachePlan | None = None
        # Diagnostic only: records per-layer build stages without synchronizing.
        self.prefill_timing = bool(prefill_timing)
        self.prefill_timing_rows = []
        self._build_stream = None
        self._maint_stream = None
        self._pending_pages = {}
        self._maint_executor: ThreadPoolExecutor | None = None
        # One raw-KV staging slot per build that may be in flight.
        self._staging = [RawKVStaging() for _ in range(imi_config.prefill_max_pending)]
        self._free_staging = list(self._staging)
        self._inflight_staging = {}
        self._chunk_staging = {}
        self.prefill_gpu_submit_seconds = 0.0
        self._raw_source_events = {}
        self._submitted_layers = set()
        self._pipeline = PrefillPipeline(imi_config.prefill_max_pending, self._install_index)

    def begin_prefill(self, *, input_lengths: list[int]) -> None:
        """Initialize prompt layout and per-layer build state."""
        self._ensure_open()
        if self._prefill_started:
            raise RuntimeError("AdaptiveIMI prefill has already started")
        if len(input_lengths) != self.batch_size:
            raise ValueError("input_lengths must match batch_size")
        if any(int(value) <= 0 for value in input_lengths):
            raise ValueError("input_lengths must be positive")
        if len(set(int(value) for value in input_lengths)) != 1:
            raise ValueError(
                "the first GPU index builder path requires equal-length prompts; "
                "ragged prefill is reserved for a future cu_seqlens contract"
            )
        if [int(value) for value in input_lengths] != self.input_lengths:
            raise ValueError("prefill input_lengths differ from request metadata")
        sequence_length = int(input_lengths[0])
        if (
            self.imi_config.static_prefix_tokens
            + self.imi_config.static_suffix_tokens
            >= sequence_length
        ):
            raise ValueError(
                "static prefix and suffix leave no indexed middle region"
            )
        if sequence_length > self.max_model_len:
            raise ValueError("prefill sequence length exceeds max_model_len")
        self._prompt_stores = [PromptLayerStore(layer, sequence_length)
                               for layer in range(self.model_config.num_layers)]
        self._prompt_layers = [store.lifecycle for store in self._prompt_stores]
        self._sequence_length = sequence_length
        self._prefill_started = True

    def update_prefill(
        self,
        *,
        layer_idx: int,
        key: torch.Tensor,
        value: torch.Tensor,
        token_range: tuple[int, int],
        batch_indices: torch.Tensor | None = None,
    ) -> None:
        """Store a prefill chunk and submit it to the index builder."""
        self._ensure_open()
        self._validate_layer(layer_idx)
        self._validate_kv(key, value)
        if not self._prefill_started:
            self.begin_prefill(input_lengths=[int(key.shape[1])] * self.batch_size)
        if batch_indices is not None:
            raise NotImplementedError(
                "partial batch prefill submission is not implemented; "
                "submit the complete batch to preserve row alignment"
            )
        start, end = (int(token_range[0]), int(token_range[1]))
        if start != 0 or end != int(key.shape[1]):
            raise NotImplementedError(
                "chunked prefill submission is reserved for the asynchronous builder path"
            )
        if (self._pending_keys[layer_idx] is not None or layer_idx in self._submitted_layers
                or self._layer_indices[layer_idx] is not None):
            raise RuntimeError(f"prefill data already submitted for layer {layer_idx}")
        self._prompt_stores[layer_idx].append(start, end, key, value)
        self._pending_keys[layer_idx] = key
        self._pending_values[layer_idx] = value
        self._record_raw_source(layer_idx, key)
        self._store_static_regions(layer_idx, key, value)

    def append_prompt_chunk(self, *, layer_idx, key, value, start, end, total):
        self._ensure_open()
        self._validate_layer(layer_idx)
        if total != self.input_lengths[0]:
            raise ValueError("chunk prompt geometry differs from request")
        self._validate_kv(key, value)
        if not self._prefill_started:
            # Initialize from the complete prompt, never the first chunk length.
            self.begin_prefill(input_lengths=self.input_lengths)
        store = self._prompt_stores[layer_idx]
        store.append(start, end, key, value)
        keys, values = store.key, store.value
        if key.is_cuda:
            if start == 0:
                self._pipeline.make_room()
                slot = self._free_staging.pop()
                self._chunk_staging[layer_idx] = slot
                middle = keys[:, self.imi_config.static_prefix_tokens:
                              total-self.imi_config.static_suffix_tokens]
                slot.begin_raw_chunks(middle)
            slot = self._chunk_staging[layer_idx]
            left = max(start, self.imi_config.static_prefix_tokens)
            right = min(end, total-self.imi_config.static_suffix_tokens)
            if left < right:
                slot.append_raw_chunk(key[:, left-start:right-start], value[:, left-start:right-start],
                                      left-self.imi_config.static_prefix_tokens)
        if end == total:
            self._pending_keys[layer_idx], self._pending_values[layer_idx] = keys, values
            self._store_static_regions(layer_idx, keys, values)
            self._record_raw_source(layer_idx, key)
            self.submit_prompt_layer(layer_idx=layer_idx)
        return keys, values

    def _record_raw_source(self, layer_idx, key):
        """Let the index build wait for this layer's K/V only, not for later model work."""
        if key.is_cuda:
            ready = torch.cuda.Event()
            ready.record(torch.cuda.current_stream(key.device))
            self._raw_source_events[layer_idx] = ready

    def finish_prefill_layer(self, *, layer_idx: int) -> None:
        """Compatibility wrapper for the explicit seal/submit boundary."""
        self.submit_prompt_layer(layer_idx=layer_idx)

    def submit_prompt_layer(self, *, layer_idx: int) -> None:
        """Seal the complete prompt once, then submit its one global index."""
        self._ensure_open()
        self._validate_layer(layer_idx)
        if self.index_builder is None:
            raise RuntimeError("AdaptiveIMI prefill requires a GPU index builder")
        key = self._pending_keys[layer_idx]
        value = self._pending_values[layer_idx]
        if key is None or value is None:
            raise RuntimeError(f"no prefill KV submitted for layer {layer_idx}")
        layout = self._make_layout(key, layer_idx)
        spec = self._partition_for_layer(layer_idx, layout)
        self._prompt_stores[layer_idx].seal()
        self._prompt_layers[layer_idx].submit()
        try:
            self._submit_build(layer_idx, key, value, layout, spec)
        except Exception:
            self._prompt_layers[layer_idx].fail()
            raise
        self._prompt_stores[layer_idx].release_inputs()
        self._submitted_layers.add(layer_idx)
        self._pending_keys[layer_idx] = None
        self._pending_values[layer_idx] = None

    def after_prefill_layer(self):
        """Reserve queue room only after this layer's model work is submitted."""
        self._pipeline.make_room()

    def _submit_build(self, layer, key, value, layout, partition_spec):
        """Submit the GPU phase from the caller; only the CPU reorder is queued."""
        from ..index.build_profile import active_pipeline_profile, PipelineBuildProfile
        enqueue = getattr(self.index_builder, "enqueue_layer", None)
        if not callable(enqueue):
            raise TypeError("AdaptiveIMI prefill requires an index builder with enqueue_layer")
        self._pipeline.make_room()
        slot = self._chunk_staging.pop(layer, None)
        preloaded = slot is not None
        if slot is None:
            slot = self._free_staging.pop()
        ready = self._raw_source_events.get(layer)
        config = IndexBuildConfig(
            partition_spec=partition_spec,
            staging=slot,
            output_leases=self._output_leases,
            partition_cache=self._partition_cache,
            raw_source_ready=ready,
            k_policy=self.imi_config.k_policy,
            target_cluster_size=self.imi_config.target_cluster_size,
            kmeans_iters=self.imi_config.kmeans_iters,
            raw_chunks_preloaded=preloaded,
        )
        timing = PipelineBuildProfile() if self.prefill_timing else None
        token = active_pipeline_profile.set(timing)
        start = perf_counter()
        try:
            if key.is_cuda:
                if self._build_stream is None:
                    self._build_stream = torch.cuda.Stream(device=key.device)
                with torch.cuda.stream(self._build_stream):
                    with timing.gpu_span("source_dependency") if timing else nullcontext():
                        self._build_stream.wait_event(ready)
                    key.record_stream(self._build_stream)
                    value.record_stream(self._build_stream)
                    task = enqueue(key=key, value=value, layout=layout, config=config)
            else:
                # Streams do not exist on CPU, where fake builders exercise the lifecycle.
                task = enqueue(key=key, value=value, layout=layout, config=config)
        except BaseException:
            self._free_staging.append(slot)
            raise
        finally:
            active_pipeline_profile.reset(token)
            self.prefill_gpu_submit_seconds += perf_counter() - start
        self._inflight_staging[layer] = slot
        try:
            self._pipeline.submit(layer, lambda: self._finish_build(layer, task, timing, key.device))
        except BaseException:
            task.cancel()
            self._inflight_staging.pop(layer)
            self._free_staging.append(slot)
            raise

    def _finish_build(self, layer, task, timing, device):
        # Only CPU reorder runs on this worker; GPU work was already submitted.
        device_context = torch.cuda.device(device) if device.type == "cuda" else nullcontext()
        with torch.inference_mode(), device_context:
            index = task.finish()
            if timing is not None:
                self.prefill_timing_rows.append(dict(layer=layer, **timing.report()))
            return index

    def _maintenance_executor(self) -> ThreadPoolExecutor:
        if self._maint_executor is None:
            self._maint_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="imi-gen-maint")
        return self._maint_executor

    def _install_index(self, layer_idx, index):
        index.validate(
            batch_size=self.batch_size,
            kv_heads=self.model_config.num_key_value_heads,
            head_dim=self.model_config.head_dim,
        )
        if index.centroid_mask is None:
            index.centroid_mask = index.cluster_sizes == 0
        self._prompt_layers[layer_idx].publish()
        self._layer_indices[layer_idx] = index
        # Pin delta storage while subsequent layers run. Only pass immutable
        # dimensions to the worker, never the index or its staging buffers.
        if index.centroids.is_cuda and self._generated_spill_chunk() is not None:
            self._pending_pages[layer_idx] = self._maintenance_executor().submit(
                GeneratedMaintenanceState.allocate_page_pair, index.centroids.device,
                index.list_keys.dtype, self.batch_size * self.model_config.num_key_value_heads,
                int(index.centroids.shape[1]), self.max_new_tokens, int(self.imi_config.page_size),
                self.model_config.head_dim)
        self._free_staging.append(self._inflight_staging.pop(layer_idx))

    def update_decode(
        self,
        *,
        layer_idx: int,
        key: torch.Tensor,
        value: torch.Tensor,
        batch_indices: torch.Tensor | None = None,
    ) -> None:
        """Update recent generated KV and schedule asynchronous flushing."""
        self._ensure_open()
        if not self._decode_prepared:
            raise RuntimeError("cannot update decode KV before prepare_decode")
        raise NotImplementedError(
            "generated KV/index update is reserved for the online update path"
        )

    def prepare_decode(self, *, supports_direct_pages: bool = False, allocation=None,
                       allow_resident=False, resident=None) -> None:
        """Allocate execution buffers and GPU cache metadata."""
        verify_runtime_methods(self)
        self._ensure_open()
        if not self._prefill_finalized:
            raise RuntimeError("cannot prepare decode before finalize_prefill")
        if self._decode_prepared:
            raise RuntimeError("AdaptiveIMI decode has already been prepared")
        for layer_idx, index in enumerate(self._layer_indices):
            if index is None:
                raise RuntimeError(f"AdaptiveIMI layer {layer_idx} index is not ready")
        if allocation is None:
            plans, reserved = plan_storage([self], lambda: [self._plan_cache()], allow_resident)
            self.cache_plan, share_execution = plans[0]
            resident = None if reserved is None else reserved[0]
        else:
            self.cache_plan, share_execution = allocation
        if resident is not None:
            size = sum(tensor_bytes(t) for pair in resident for t in pair)
            self.cache_plan = replace(self.cache_plan, cache_pages=0, resident_bytes=size)
        logger.info("AdaptiveIMI storage=%s lengths=%s shared=%s plan=%s",
                    "resident" if resident is not None else "paged",
                    self.input_lengths, share_execution, self.cache_plan)
        shared_kv = None
        spill_chunk = self._generated_spill_chunk()
        if spill_chunk is not None:
            device = self._layer_indices[0].centroids.device
            self._maint_stream = torch.cuda.Stream(device=device) if device.type == "cuda" else None
        for layer_idx, index in enumerate(self._layer_indices):
            cache_workspace = self._allocate_cache_workspace(
                index, cache_pages=self.cache_plan.cache_pages,
                supports_direct_pages=supports_direct_pages, shared_kv=shared_kv,
                resident=None if resident is None else resident[layer_idx],
            )
            if share_execution:
                base = cache_workspace.base
                if shared_kv is None:
                    shared_kv = (base.execution_keys, base.execution_values)
                shape = (base.groups, base.max_prefix_tokens, 1, self.model_config.head_dim)
                base.private_prefix = (base.execution_keys.new_empty(shape),
                                       base.execution_values.new_empty(shape))
            static_key, static_value = self.static_kv(layer_idx)
            static_tokens = int(static_key.shape[2])
            if static_tokens > 0:
                keys, values = cache_workspace.base.prefix_kv
                keys[:, :static_tokens, 0, :].copy_(
                    static_key.reshape(cache_workspace.groups, static_tokens, self.model_config.head_dim)
                )
                values[:, :static_tokens, 0, :].copy_(
                    static_value.reshape(cache_workspace.groups, static_tokens, self.model_config.head_dim)
                )
            if spill_chunk is not None:
                pages = self._pending_pages.pop(layer_idx, None)
                cache_workspace.generated_maintenance = GeneratedMaintenanceState.allocate(
                    index=index,
                    groups=cache_workspace.groups,
                    head_dim=self.model_config.head_dim,
                    static_tokens=static_tokens,
                    max_new_tokens=int(self.max_new_tokens),
                    spill_chunk=spill_chunk,
                    page_size=int(self.imi_config.page_size),
                    pages_per_cluster=int(self.imi_config.pages_per_cluster),
                    retrieval_budget=float(self.imi_config.retrieval_budget),
                    maint_stream=self._maint_stream,
                    executor=self._maintenance_executor(),
                    page_pair=pages.result() if pages is not None else None,
                )
                cache_workspace.generated_maintenance.fixed_commit = self.imi_config.generated_fixed_commit
            self._decode_workspaces[layer_idx] = cache_workspace.base
            self._cache_workspaces[layer_idx] = cache_workspace
        self._decode_prepared = True

    def close(self) -> None:
        """Stop workers and release all resources."""
        failure = None
        try:
            self._pipeline.close()
        except Exception as exc:
            failure = exc
        for workspace in self._cache_workspaces:
            if workspace is not None and workspace.generated_maintenance is not None:
                workspace.generated_maintenance.close()
        if self._maint_executor is not None:
            self._maint_executor.shutdown(wait=True, cancel_futures=True)
            self._pending_pages.clear()
            self._maint_executor = None
        self._maint_stream = None
        self._close_prefill_staging()
        for store in getattr(self, "_prompt_stores", []):
            store.release_inputs()
        self._layer_indices = []
        self._pending_keys = []
        self._pending_values = []
        self._static_keys = []
        self._static_values = []
        self._decode_workspaces = []
        self._cache_workspaces = []
        self._output_leases.close()
        self._chunk_staging.clear()
        self._raw_source_events.clear()
        self._build_stream = None
        self._closed = True
        if failure is not None:
            for layer in getattr(self, "_prompt_layers", []):
                if layer.phase is not PromptLayerPhase.READY:
                    layer.fail()
            raise failure

    def _close_prefill_staging(self) -> None:
        """Release the staging slots after pending builds have joined."""
        for staging in self._staging:
            staging.close()

    def finalize_prefill(self) -> None:
        """Verify that every layer has published an index."""
        self._ensure_open()
        if not self._prefill_started:
            raise RuntimeError("cannot finalize AdaptiveIMI prefill before begin_prefill")
        self._pipeline.close()
        missing = [idx for idx, value in enumerate(self._layer_indices) if value is None]
        if missing:
            raise RuntimeError(f"AdaptiveIMI prefill layers are not indexed: {missing}")
        self._close_prefill_staging()
        self._prefill_finalized = True

    def layer_index(self, layer_idx: int) -> LayerIndex:
        self._ensure_open()
        self._validate_layer(layer_idx)
        index = self._layer_indices[layer_idx]
        if index is None:
            raise RuntimeError(f"AdaptiveIMI layer {layer_idx} index is not ready")
        return index

    def static_kv(self, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        self._ensure_open()
        self._validate_layer(layer_idx)
        key = self._static_keys[layer_idx]
        value = self._static_values[layer_idx]
        if key is None or value is None:
            raise RuntimeError(f"AdaptiveIMI layer {layer_idx} static KV is not ready")
        return key, value

    def decode_workspace(self, layer_idx: int) -> DecodeWorkspace:
        self._ensure_open()
        self._validate_layer(layer_idx)
        if not self._decode_prepared:
            raise RuntimeError("AdaptiveIMI decode workspace is not prepared")
        workspace = self._decode_workspaces[layer_idx]
        if workspace is None:
            raise RuntimeError(f"AdaptiveIMI decode workspace is not ready for layer {layer_idx}")
        return workspace

    def cache_aware_workspace(self, layer_idx: int) -> CacheAwareWorkspace | ResidentWorkspace:
        self._ensure_open()
        self._validate_layer(layer_idx)
        if not self._decode_prepared:
            raise RuntimeError("AdaptiveIMI cache-aware workspace is not prepared")
        workspace = self._cache_workspaces[layer_idx]
        if workspace is None:
            raise RuntimeError(
                f"AdaptiveIMI cache-aware workspace is not ready for layer {layer_idx}"
            )
        return workspace

    @property
    def decode_prepared(self) -> bool:
        return self._decode_prepared

    def _candidate_count(self, index: LayerIndex) -> int:
        clusters = int(index.cluster_sizes.shape[1]) - 1
        if clusters < 1:
            raise ValueError("index requires at least one non-padding cluster column")
        if self.imi_config.candidate_mode == "all":
            return clusters
        return max(1, min(clusters, round(clusters * self.imi_config.retrieval_budget)))

    def _generated_spill_chunk(self) -> int | None:
        chunk = self.imi_config.generated_spill_chunk
        if chunk is None or int(self.max_new_tokens) <= 2 * int(chunk):
            return None
        return int(chunk)

    @property
    def has_generated_maintenance(self) -> bool:
        return self._generated_spill_chunk() is not None

    def _allocate_decode_workspace(
        self,
        index: LayerIndex,
        *,
        execution_stride: int | None = None,
        shared_kv=None,
    ) -> DecodeWorkspace:
        static_tokens = (
            int(self.imi_config.static_prefix_tokens)
            + int(self.imi_config.static_suffix_tokens)
        )
        middle_tokens = int(index.list_keys.shape[2])
        retrieval_tokens = max(1, int(middle_tokens * self.imi_config.retrieval_budget))
        groups = self.batch_size * self.model_config.num_key_value_heads
        nprobe = self._candidate_count(index)
        spill_chunk = self._generated_spill_chunk()
        max_recent = (2 * spill_chunk) if spill_chunk is not None else int(self.max_new_tokens)
        delta_budget = (
            compute_delta_budget(
                max_new_tokens=int(self.max_new_tokens),
                retrieval_budget=float(self.imi_config.retrieval_budget),
                page_size=int(self.imi_config.page_size),
            )
            if spill_chunk is not None
            else 0
        )
        if execution_stride is None:
            execution_stride = (
                static_tokens
                + retrieval_tokens
                + max_recent
                + delta_budget
                + 1
            )
        device = index.centroids.device
        dtype = index.list_keys.dtype
        shape = (groups, execution_stride, 1, self.model_config.head_dim)
        if shared_kv is None:
            shared_kv = (torch.empty(shape, dtype=dtype, device=device),
                         torch.empty(shape, dtype=dtype, device=device))
        elif any(t.shape != shape or t.device != device or t.dtype != dtype for t in shared_kv):
            raise ValueError("incompatible shared execution geometry")
        return DecodeWorkspace(
            execution_keys=shared_kv[0],
            execution_values=shared_kv[1],
            valid_lengths=torch.zeros(groups, dtype=torch.int32, device=device),
            similarity=torch.empty(
                (groups, int(index.centroids.shape[1])),
                dtype=torch.float32,
                device=device,
            ).contiguous(),
            selected_clusters=torch.empty(
                (groups, nprobe),
                dtype=torch.int64,
                device=device,
            ).contiguous(),
            source_offsets=torch.empty((groups, nprobe), dtype=torch.int32, device=device),
            copy_sizes=torch.empty((groups, nprobe), dtype=torch.int32, device=device),
            destination_offsets=torch.empty((groups, nprobe), dtype=torch.int32, device=device),
            copy_counts=torch.empty((groups,), dtype=torch.int32, device=device),
            static_length=torch.tensor(static_tokens, dtype=torch.int32, device=device),
            prefix_length=torch.tensor(static_tokens, dtype=torch.int32, device=device),
            recent_counts=torch.zeros(groups, dtype=torch.int32, device=device),
            max_recent_tokens=max_recent,
            max_prefix_tokens=static_tokens + max_recent,
            retrieval_budget_tokens=retrieval_tokens,
            selection_scratch=torch.empty((2, groups, int(index.centroids.shape[1])),
                                          dtype=torch.int64, device=device),
            prompt_budgets=torch.full((groups,), retrieval_tokens, dtype=torch.int32, device=device),
            probe_limits=torch.full((groups,), nprobe, dtype=torch.int32, device=device),
        )

    def cache_demand(self):
        """Measure fixed workspaces and index coverage before allocating pages."""
        config = self.imi_config
        page_size = int(config.page_size)
        groups = self.batch_size * self.model_config.num_key_value_heads
        layers = self.model_config.num_layers
        widest = max(self._layer_indices, key=lambda index: int(index.cluster_sizes.shape[1]))
        useful_pages = max(int(((index.cluster_sizes + page_size - 1) // page_size).sum(1).max())
                           for index in self._layer_indices)
        element = widest.list_keys.element_size()
        # Payload K/V plus per-page slot, free-list, hash and promotion-queue metadata.
        page_bytes = layers * groups * (2 * page_size * self.model_config.head_dim * element + 128)
        device = widest.centroids.device
        if device.type != "cuda":
            return CacheDemand(0, page_bytes, useful_pages, 0, 0, self.input_lengths[0])
        probe = self._allocate_cache_workspace(widest, cache_pages=1)
        # Besides the workspace: promotion ranks/scratch and graph-private top-k buffers.
        fixed_bytes = layers * (tensor_bytes(probe) + groups * int(widest.cluster_sizes.shape[1]) * 64)
        savings = ((layers - 1) * probe.execution_stride - layers * probe.max_prefix_tokens
                   ) * groups * self.model_config.head_dim * 2 * element
        retrieval = probe.retrieval_budget_tokens
        return CacheDemand(fixed_bytes, page_bytes, useful_pages, savings, retrieval, self.input_lengths[0])

    def _plan_cache(self) -> tuple[CachePlan, bool]:
        d = self.cache_demand()
        fixed_bytes, page_bytes, useful_pages = d.fixed_bytes, d.page_bytes, d.useful_pages
        savings, retrieval = d.shared_savings, d.retrieval_tokens
        config = self.imi_config
        page_size = config.page_size
        device = self._layer_indices[0].centroids.device
        if device.type != "cuda":
            return plan_cache_pages(free_bytes=2**62, reserve_bytes=0, fixed_bytes=0, page_bytes=page_bytes,
                                    useful_pages=useful_pages, requested_pages=config.cache_pages,
                                    memory_limit_bytes=config.cache_memory_bytes), False
        # Return cached blocks to the driver so the device figure is the real headroom.
        torch.cuda.empty_cache()
        free_bytes, _ = torch.cuda.mem_get_info(device)
        # Keep the in-place fast path when two full retrievals already fit.
        # Under pressure, trade a per-layer prefix copy for a larger page cache.
        budget = (free_bytes - config.cache_reserve_bytes - fixed_bytes) // page_bytes
        limit = config.cache_memory_bytes
        share = (self.batch_size > 1 and savings > 0 and budget * page_size < 2 * retrieval
                 and budget < useful_pages and (limit is None or limit // page_bytes > budget)
                 and (config.cache_pages is None or config.cache_pages > budget))
        if share:
            fixed_bytes -= savings
        plan = plan_cache_pages(free_bytes=free_bytes, reserve_bytes=config.cache_reserve_bytes,
                                fixed_bytes=fixed_bytes, page_bytes=page_bytes, useful_pages=useful_pages,
                                requested_pages=config.cache_pages,
                                memory_limit_bytes=config.cache_memory_bytes)
        return plan, share

    def _allocate_cache_workspace(
        self,
        index: LayerIndex,
        *,
        cache_pages: int,
        base: DecodeWorkspace | None = None,
        supports_direct_pages: bool = False,
        shared_kv=None,
        resident=None,
    ) -> CacheAwareWorkspace | ResidentWorkspace:
        """Allocate the minimum metadata required by the legacy cache-plan ABI."""
        page_size = int(self.imi_config.page_size)
        pages_per_cluster = int(self.imi_config.pages_per_cluster)
        buffer_cluster_num = int(self.imi_config.buffer_cluster_num)
        groups = self.batch_size * self.model_config.num_key_value_heads
        n_clusters = int(index.cluster_sizes.shape[1])
        nprobe = self._candidate_count(index)
        middle_tokens = int(index.list_keys.shape[2])
        retrieval_tokens = max(1, int(self.imi_config.retrieval_budget * middle_tokens))
        retrieval_pages = max(1, (retrieval_tokens + page_size - 1) // page_size)
        required_buffer_pages = max(
            buffer_cluster_num,
            retrieval_pages,
        ) * pages_per_cluster
        # Hard token budget bounds compact KV independently of fragmented pages.
        selected_clusters_bound = min(nprobe, retrieval_tokens)
        selected_page_bound = (retrieval_tokens + (page_size - 1) * selected_clusters_bound) // page_size
        required_buffer_pages = max(required_buffer_pages, selected_page_bound)
        hash_size = 1 << (max(cache_pages * 4, 16) - 1).bit_length()
        # Both lookup and publication use zero key columns for direct addressing.
        direct = resident is None and supports_direct_pages and _direct_table_fits(index, page_size, hash_size)
        spill_chunk = self._generated_spill_chunk()
        max_recent = (2 * spill_chunk) if spill_chunk is not None else int(self.max_new_tokens)
        delta_budget = (
            compute_delta_budget(
                max_new_tokens=int(self.max_new_tokens),
                retrieval_budget=float(self.imi_config.retrieval_budget),
                page_size=page_size,
            )
            if spill_chunk is not None
            else 0
        )
        execution_stride = (
            int(self.imi_config.static_prefix_tokens)
            + int(self.imi_config.static_suffix_tokens)
            + retrieval_tokens
            + max_recent
            + delta_budget
            + 1
        )
        if base is None:
            base = self._allocate_decode_workspace(index, execution_stride=execution_stride, shared_kv=shared_kv)
        if resident is not None:
            keys, values = resident
            keys.copy_(index.list_keys, non_blocking=True)
            values.copy_(index.list_values, non_blocking=True)
            return ResidentWorkspace(base, keys, values)
        device = index.centroids.device
        int32 = {"dtype": torch.int32, "device": device}
        int64 = {"dtype": torch.int64, "device": device}
        buffer_shape = (groups, required_buffer_pages)
        probe_shape = (groups, nprobe)
        cluster_shape = (groups, n_clusters)
        return CacheAwareWorkspace(
            base=base,
            cache_keys=torch.empty(
                (groups, cache_pages, page_size, 1, self.model_config.head_dim),
                dtype=index.list_keys.dtype,
                device=device,
            ).contiguous(),
            cache_values=torch.empty(
                (groups, cache_pages, page_size, 1, self.model_config.head_dim),
                dtype=index.list_keys.dtype,
                device=device,
            ).contiguous(),
            hash_keys=torch.full((groups, 0 if direct else hash_size), -1, **int64).contiguous(),
            hash_values=torch.full((groups, hash_size), -1, **int32).contiguous(),
            slot_keys=torch.full((groups, cache_pages), -1, **int64).contiguous(),
            cluster_state=torch.zeros(cluster_shape, dtype=torch.int8, device=device).contiguous(),
            hot_pages=torch.zeros((groups,), **int32).contiguous(),
            cold_pages=torch.zeros((groups,), **int32).contiguous(),
            free_slots=torch.arange(cache_pages, dtype=torch.int32, device=device)
            .view(1, -1)
            .expand(groups, -1)
            .contiguous(),
            free_counts=torch.full((groups,), cache_pages, **int32).contiguous(),
            miss_offsets=torch.empty(buffer_shape, **int32).contiguous(),
            miss_sizes=torch.empty(buffer_shape, **int32).contiguous(),
            miss_cumsum=torch.empty(buffer_shape, **int32).contiguous(),
            miss_cluster_cumsum=torch.empty(buffer_shape, **int32).contiguous(),
            miss_counts=torch.zeros((groups,), **int32).contiguous(),
            miss_copy_offsets=torch.empty(buffer_shape, **int32).contiguous(),
            miss_copy_sizes=torch.empty(buffer_shape, **int32).contiguous(),
            miss_copy_cumsum=torch.empty(buffer_shape, **int32).contiguous(),
            miss_copy_counts=torch.zeros((groups,), **int32).contiguous(),
            cluster_copy_offsets=torch.empty(probe_shape, **int32).contiguous(),
            cluster_copy_sizes=torch.empty(probe_shape, **int32).contiguous(),
            cluster_copy_cumsum=torch.empty(probe_shape, **int32).contiguous(),
            cluster_copy_counts=torch.zeros((groups,), **int32).contiguous(),
            miss_page_keys=torch.empty(buffer_shape, **int64).contiguous(),
            admit_starts=torch.full(probe_shape, -1, **int32).contiguous(),
            hit_offsets=torch.empty(buffer_shape, **int32).contiguous(),
            hit_sizes=torch.empty(buffer_shape, **int32).contiguous(),
            hit_cumsum=torch.empty(buffer_shape, **int32).contiguous(),
            hit_counts=torch.zeros((groups,), **int32).contiguous(),
            promote_src_offsets=torch.empty(buffer_shape, **int32).contiguous(),
            promote_dst_slots=torch.empty(buffer_shape, **int32).contiguous(),
            promote_sizes=torch.empty(buffer_shape, **int32).contiguous(),
            promote_counts=torch.zeros((groups,), **int32).contiguous(),
            page_size=page_size,
            cache_pages=cache_pages,
            buffer_pages=required_buffer_pages,
            hash_size=hash_size,
        )

    def _make_layout(self, key: torch.Tensor, layer_idx: int) -> PrefillLayout:
        if self._sequence_length is None:
            raise RuntimeError("prefill sequence length is not initialized")
        return PrefillLayout.from_kv(
            key,
            static_prefix_tokens=self.imi_config.static_prefix_tokens,
            static_suffix_tokens=self.imi_config.static_suffix_tokens,
            token_counts=self.input_lengths,
        )

    def _partition_for_layer(self, layer_idx: int, layout: PrefillLayout) -> dict[str, Any]:
        partition = self.imi_config.partition
        if partition == "learned":
            return load_partition_spec(
                self.imi_config.partition_path,
                layer_idx=layer_idx,
                layer_count=self.model_config.num_layers,
                kv_heads=layout.kv_heads,
                head_dim=layout.head_dim,
            )
        if partition in {"auto", "sequential_rope_pairs"}:
            return build_sequential_rope_partition(
                kv_heads=layout.kv_heads,
                head_dim=layout.head_dim,
            )
        raise ValueError(
            "raw_sequential is not compatible with the current native 8-way "
            "RoPE-pair builder contract"
        )

    def _store_static_regions(
        self,
        layer_idx: int,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> None:
        prefix = int(self.imi_config.static_prefix_tokens)
        suffix = int(self.imi_config.static_suffix_tokens)
        static_total = prefix + suffix
        static_key = torch.empty(
            (
                self.batch_size,
                self.model_config.num_key_value_heads,
                static_total,
                self.model_config.head_dim,
            ),
            dtype=key.dtype,
            device=key.device,
        )
        static_value = torch.empty_like(static_key)
        if prefix:
            static_key[:, :, :prefix].copy_(key[:, :prefix].transpose(1, 2))
            static_value[:, :, :prefix].copy_(value[:, :prefix].transpose(1, 2))
        if suffix:
            static_key[:, :, prefix:].copy_(key[:, -suffix:].transpose(1, 2))
            static_value[:, :, prefix:].copy_(value[:, -suffix:].transpose(1, 2))
        self._static_keys[layer_idx] = static_key
        self._static_values[layer_idx] = static_value

    def _validate_kv(self, key: torch.Tensor, value: torch.Tensor) -> None:
        if key.shape != value.shape or key.ndim != 4:
            raise ValueError("AdaptiveIMI expects matching BTHD key/value tensors")
        expected = (
            self.batch_size,
            self.model_config.num_key_value_heads,
            self.model_config.head_dim,
        )
        if (key.shape[0], key.shape[2], key.shape[3]) != expected:
            raise ValueError(
                "AdaptiveIMI expects K/V shape "
                f"[{self.batch_size}, tokens, {expected[1]}, {expected[2]}]"
            )
        if str(self.device).startswith("cuda") and not key.is_cuda:
            raise RuntimeError("AdaptiveIMI CUDA request received non-CUDA K/V")

    def _validate_layer(self, layer_idx: int) -> None:
        if not 0 <= int(layer_idx) < self.model_config.num_layers:
            raise IndexError(f"layer_idx out of range: {layer_idx}")

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("AdaptiveIMI KV cache is closed")


seal_protected_class(
    AdaptiveIMIKVCache,
    AdaptiveIMIKVCache._PROTECTED_METHODS,
)
