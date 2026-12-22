"""GPU index builder over the eight-way subspace k-means extension."""

from contextlib import nullcontext
from typing import Any, Optional

import torch

from ..kernels import native
from .layout import PrefillLayout
from .metadata import LayerIndex
from .partition import choose_k_values


class NativeGpuIMIIndexBuilder:
    """Calls only the standalone hybrid_8way CUDA builder and reorder ABI."""

    def __init__(
        self,
        *,
        builder_module: Optional[Any] = None,
    ) -> None:
        self._builder = builder_module or native.load_index_builder()

    def enqueue_layer(self, *, key, value, layout, config):
        """Submit GPU work; retain staging/source ownership until finish or cancel."""
        staging = config.staging
        lease = staging.lease()
        lease.__enter__()
        try:
            return self._enqueue_layer(key=key, value=value, layout=layout, config=config, lease=lease)
        except BaseException:
            try:
                if staging.stream is not None:
                    staging.stream.synchronize()
                if key.is_cuda:
                    torch.cuda.current_stream(key.device).synchronize()
            finally:
                lease.__exit__(None, None, None)
            raise

    def _enqueue_layer(self, *, key, value, layout, config, lease):
        layout.validate()
        from .build_profile import active_pipeline_profile
        timing = active_pipeline_profile.get()
        if timing is not None:
            timing.start()
        config.validate()
        self._validate_inputs(key, value, layout)
        staging = config.staging
        middle_key = key[:, layout.middle_start : layout.sequence_length - layout.static_suffix_tokens]
        middle_value = value[:, layout.middle_start : layout.sequence_length - layout.static_suffix_tokens]
        # Native builder uses all four strides; retain the source view.
        build_key = middle_key.transpose(1, 2)
        if not build_key.is_cuda:
            raise RuntimeError("NativeGpuIMIIndexBuilder requires CUDA K/V tensors")

        if timing is not None:
            timing.mark("build_key_layout")
        partition = dict(config.partition_spec or {})
        if config.explicit_k_values is not None:
            partition["k_values"] = list(config.explicit_k_values)
        dim_ids, dim_masks = config.partition_cache.get(
            partition,
            batch_size=int(build_key.shape[0]),
            kv_heads=int(build_key.shape[1]),
            head_dim=int(build_key.shape[3]),
            device=build_key.device,
        )
        if timing is not None:
            timing.mark("partition_metadata")
        k_values = choose_k_values(
            partition, token_count=int(build_key.shape[2]),
            target_cluster_size=config.target_cluster_size, policy=config.k_policy)
        if timing is not None:
            timing.mark("k_policy_cpu")
        parameter_sources = config.partition_cache.get_build_parameters(
            rows=int(build_key.shape[0]) * int(build_key.shape[1]),
            tokens=int(build_key.shape[2]), k_values=k_values, device=build_key.device)
        cpu_counts, token_counts, k_values_tensor, _cpu_k = parameter_sources
        if timing is not None:
            timing.mark("build_parameter_cache")
        output_shape = (int(key.shape[0]), int(key.shape[2]), int(build_key.shape[2]), int(key.shape[3]))
        list_keys, list_values = config.output_leases.allocate(output_shape, key.dtype, key.device)
        reorder = getattr(self._builder, "reorder_raw_kv_by_token_ids_bthd", None)
        if reorder is None:
            raise RuntimeError("hybrid builder reorder_raw_kv_by_token_ids_bthd symbol is unavailable")
        if timing is not None:
            timing.mark("pinned_output_allocation")
        stream = torch.cuda.current_stream(key.device)
        staging.prepare(middle_key)
        if timing is not None:
            timing.mark("raw_pinned_staging_prepare")
        copy_stream = staging.stream
        if config.raw_chunks_preloaded:
            if staging.raw_chunks_end != int(middle_key.shape[1]):
                raise RuntimeError("raw KV staging does not cover the complete indexed region")
            source_key, source_value = middle_key, middle_value
        else:
            # Raw KV depends only on model production, never on prior builds.
            copy_stream.wait_event(config.raw_source_ready)
            middle_key.record_stream(copy_stream)
            middle_value.record_stream(copy_stream)
            with torch.cuda.stream(copy_stream):
                source_key = middle_key.contiguous()
                source_value = middle_value.contiguous()
                source_key.record_stream(copy_stream)
                source_value.record_stream(copy_stream)
                with timing.gpu_span("raw_kv_d2h") if timing else nullcontext():
                    staging.keys.copy_(source_key, non_blocking=True)
                    staging.values.copy_(source_value, non_blocking=True)
        if timing is not None:
            timing.mark("raw_kv_d2h_submit")
        with timing.gpu_span("native_build") if timing else nullcontext():
            outputs = self._call_builder(
                build_key, token_counts, dim_ids, dim_masks, k_values_tensor,
                config.kmeans_iters, max(k_values),
                max(1, min(self._product(k_values), int(build_key.shape[2]))),
            )
        if timing is not None:
            timing.mark("native_build_submit")
        if len(outputs) == 5:
            token_ids, sizes, offsets, counts, centroids = outputs
        elif len(outputs) == 6:
            token_ids, sizes, offsets, counts, centroids, _routing = outputs
        elif len(outputs) == 8:
            _, _, token_ids, _, sizes, offsets, counts, centroids = outputs
        else:
            raise RuntimeError(f"hybrid builder returned {len(outputs)} tensors; expected 5, 6 or 8")
        centroids, sizes, offsets, centroid_mask = self._materialize_decode_metadata(
            centroids, sizes, offsets, counts)
        if timing is not None:
            timing.mark("metadata_materialize")
        staging.prepare_token_ids(token_ids)
        if timing is not None:
            timing.mark("token_id_staging_prepare")
        metadata_ready = torch.cuda.Event()
        metadata_ready.record(stream)
        done = torch.cuda.Event()
        token_ids.record_stream(copy_stream)
        with torch.cuda.stream(copy_stream):
            copy_stream.wait_event(metadata_ready)
            with timing.gpu_span("metadata_d2h") if timing else nullcontext():
                staging.token_ids.copy_(token_ids, non_blocking=True)
            done.record(copy_stream)
        if timing is not None:
            timing.mark("metadata_d2h_submit")
        index = LayerIndex(
            list_keys=list_keys, list_values=list_values, centroids=centroids,
            cluster_sizes=sizes, cluster_offsets=offsets, cluster_counts=counts,
            token_counts=token_counts, token_ids_by_cluster=token_ids, centroid_mask=centroid_mask)
        return PendingIndexBuild(index, layout, reorder, staging, lease,
                                 done, cpu_counts, (source_key, source_value, build_key,
                                 dim_ids, dim_masks, k_values_tensor, outputs, parameter_sources), timing)

    @staticmethod
    def _materialize_decode_metadata(
        centroids: torch.Tensor,
        sizes: torch.Tensor,
        offsets: torch.Tensor,
        counts: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Reserve the final cluster ID for padding, as required by decode."""
        rows, compact_clusters = sizes.shape
        if (
            centroids.ndim != 3
            or centroids.shape[:2] != sizes.shape
            or offsets.shape != (rows, compact_clusters + 1)
            or counts.shape != (rows,)
        ):
            raise ValueError("GPU builder returned inconsistent compact metadata shapes")
        if centroids.is_cuda:
            full_centroids = torch.empty((rows, compact_clusters+1, centroids.shape[-1]),
                                         dtype=centroids.dtype, device=centroids.device)
            full_centroids[:, -1].zero_()
            full_sizes = torch.empty((rows, compact_clusters+1), dtype=sizes.dtype, device=sizes.device)
            centroid_mask = torch.empty_like(full_sizes, dtype=torch.bool)
            native.load_index_builder().materialize_hybrid_decode_metadata(
                centroids, sizes, counts, full_centroids, full_sizes, centroid_mask)
            full_offsets = torch.cat((offsets, offsets[:, -1:]), dim=1)
            return full_centroids, full_sizes, full_offsets, centroid_mask
        cluster_ids = torch.arange(compact_clusters, device=sizes.device).view(1, -1)
        active = (cluster_ids < counts.view(-1, 1)) & (sizes > 0)
        active_sizes = torch.where(active, sizes, torch.zeros_like(sizes))
        full_sizes = torch.cat((active_sizes, torch.zeros_like(sizes[:, :1])), dim=1)
        full_offsets = torch.cat((offsets, offsets[:, -1:]), dim=1)
        full_centroids = torch.cat((centroids, torch.zeros_like(centroids[:, :1])), dim=1)
        centroid_mask = torch.cat(
            (~active, torch.ones_like(active[:, :1])), dim=1
        )
        return full_centroids, full_sizes, full_offsets, centroid_mask

    def _call_builder(self, *args: Any) -> Any:
        fn = getattr(self._builder, "run_hybrid_8way_kmeans", None)
        if fn is None:
            raise RuntimeError("hybrid_8way_builder_cpp run_hybrid_8way_kmeans symbol is unavailable")
        try:
            return fn(*args)
        except Exception as exc:
            raise RuntimeError("native AdaptiveIMI GPU index builder invocation failed") from exc

    @staticmethod
    def _validate_inputs(key: torch.Tensor, value: torch.Tensor, layout: PrefillLayout) -> None:
        if key.shape != value.shape or key.ndim != 4:
            raise ValueError("GPU index builder expects matching BTHD key/value tensors")
        if tuple(key.shape) != (
            layout.batch_size,
            layout.sequence_length,
            layout.kv_heads,
            layout.head_dim,
        ):
            raise ValueError("K/V shape does not match PrefillLayout")
        if key.device != value.device or key.dtype != value.dtype:
            raise ValueError("GPU index builder requires matching K/V device and dtype")
        if key.dtype not in (torch.float16, torch.bfloat16):
            raise ValueError("hybrid GPU builder supports only float16 or bfloat16 K/V")

    @staticmethod
    def _product(values: list[int]) -> int:
        result = 1
        for value in values:
            result *= int(value)
        return result


class PendingIndexBuild:
    """A CPU reorder task owning all in-flight DMA sources and its staging slot."""
    def __init__(self, index, layout, reorder, staging, lease, done, cpu_counts, sources, profile):
        self.index, self.layout, self.reorder = index, layout, reorder
        self.staging, self.lease = staging, lease
        self.done, self.cpu_counts, self.sources, self.profile = done, cpu_counts, sources, profile
        self.finished = False

    def _release(self):
        self.sources = ()
        self.lease.__exit__(None, None, None)
        self.finished = True

    def cancel(self):
        if not self.finished:
            self.done.synchronize()
            self._release()

    def finish(self):
        if self.finished:
            raise RuntimeError("index task already finished")
        # Do not release a lease after a failed DMA wait: memory may still be in use.
        self.done.synchronize()
        try:
            if self.profile is not None:
                self.profile.mark("pending_queue_and_dma_join")
            try:
                self.reorder(self.staging.keys, self.staging.values, self.staging.token_ids,
                             self.cpu_counts, self.index.list_keys, self.index.list_values)
            except Exception as exc:
                raise RuntimeError("native AdaptiveIMI KV reorder invocation failed") from exc
            if self.profile is not None:
                self.profile.mark("cpu_reorder")
            self.index.validate(batch_size=self.layout.batch_size, kv_heads=self.layout.kv_heads,
                                head_dim=self.layout.head_dim)
            if self.profile is not None:
                self.profile.mark("index_validation")
            return self.index
        finally:
            self._release()
