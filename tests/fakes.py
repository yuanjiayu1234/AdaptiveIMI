"""Small fake components used to validate public interface contracts.

These fakes intentionally perform no neural-network computation. They make it
possible to test engine/backend/model boundaries before CUDA kernels exist.
"""

from dataclasses import dataclass
from typing import Any

import torch

from adaptive_imi.attention.base import AttentionBackendCapabilities
from adaptive_imi.config.model import ModelConfig


@dataclass
class FakeSession:
    """Records lifecycle calls made by a fake attention backend."""

    events: list[tuple[str, int | None]]
    batch_size: int


class FakeAttentionBackend:
    """Minimal backend that returns Q and records all calls."""

    capabilities = AttentionBackendCapabilities(graph_decode=True, chunked_prefill=False)

    def __init__(self) -> None:
        self.events: list[tuple[str, int | None]] = []

    def create_session(self, model_config, request):
        self.events.append(("create_session", request.batch_size))
        request.validate()
        return FakeSession(self.events, request.batch_size)

    def forward_prefill(self, query, key, value, *, layer_idx, session):
        self.events.append(("forward_prefill", layer_idx))
        # Preserve the model-facing attention output shape.
        return query

    def forward_decode(self, query, key, value, *, layer_idx, session):
        self.events.append(("forward_decode", layer_idx))
        return query

    def finalize_prefill(self, session):
        self.events.append(("finalize_prefill", None))

    def prepare_decode(self, session):
        self.events.append(("prepare_decode", None))

    def close_session(self, session):
        self.events.append(("close_session", None))


class FakeModelAdapter:
    """Model-shaped fake used to test the attention callback boundary."""

    config = ModelConfig(
        model_type="fake",
        num_layers=2,
        hidden_size=8,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=4,
        vocab_size=32,
    )

    devices = ["cpu"]

    def encode(self, prompts: list[str]) -> torch.Tensor:
        # Use a fixed two-token prompt so both prefill and decode paths are
        # exercised by the end-to-end engine test.
        return torch.zeros((len(prompts), 2), dtype=torch.long)

    def input_lengths(self, input_ids: torch.Tensor) -> list[int]:
        return [int(input_ids.shape[1])] * int(input_ids.shape[0])

    def decode(self, token_ids: torch.Tensor) -> list[str]:
        return [""] * int(token_ids.shape[0])

    def embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        return torch.zeros((*input_ids.shape, self.config.hidden_size))

    def layer_forward(
        self,
        layer_idx: int,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        attention,
        *,
        prefill: bool,
    ) -> torch.Tensor:
        q = torch.zeros((hidden_states.shape[0], hidden_states.shape[1], 2, 4))
        k = torch.zeros((hidden_states.shape[0], 1, 2, 4))
        v = torch.zeros((hidden_states.shape[0], 1, 2, 4))
        attended = attention(q, k, v, layer_idx=layer_idx, prefill=prefill)
        if attended.shape[1] == 1 and hidden_states.shape[1] != 1:
            attended = attended.expand(-1, hidden_states.shape[1], -1, -1)
        return hidden_states + attended.reshape(hidden_states.shape[0], hidden_states.shape[1], -1)

    def final_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return torch.zeros((hidden_states.shape[0], 1, self.config.vocab_size))

    def sample(self, logits: torch.Tensor, sampling_params: Any) -> torch.Tensor:
        return torch.zeros((logits.shape[0], 1), dtype=torch.long)


class FakeIndexTicket:
    """Index build ticket for fake builders; ``build`` runs when the worker finishes it."""

    def __init__(self, build):
        self._build = build

    def finish(self):
        return self._build()

    def cancel(self):
        pass


def build_native_layer(builder, *, key, value, layout, partition_spec, staging=None,
                       output_leases=None, partition_cache=None, **options):
    """One blocking build through the native builder's only entry point."""
    from adaptive_imi.index.builder import IndexBuildConfig
    from adaptive_imi.index.host_pool import PinnedOutputPool, RequestOutputLeases
    from adaptive_imi.index.partition_cache import PartitionTensorCache
    from adaptive_imi.index.staging import RawKVStaging

    owned = RawKVStaging() if staging is None else None
    ready = torch.cuda.Event()
    ready.record(torch.cuda.current_stream(key.device))
    config = IndexBuildConfig(
        partition_spec=partition_spec, staging=staging or owned,
        output_leases=output_leases or RequestOutputLeases(PinnedOutputPool(), str(key.device)),
        partition_cache=partition_cache or PartitionTensorCache(), raw_source_ready=ready, **options)
    try:
        return builder.enqueue_layer(key=key, value=value, layout=layout, config=config).finish()
    finally:
        if owned is not None:
            owned.close()
