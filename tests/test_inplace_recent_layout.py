"""CPU layout contract tests for in-place static + recent KV in execution buffers."""

import pytest
import torch

from adaptive_imi.cache.decode import DecodeWorkspace


class _FakeInplaceOps:
    def __init__(self) -> None:
        self.calls: list[int] = []

    def append_recent_inplace(
        self,
        current_keys: torch.Tensor,
        current_values: torch.Tensor,
        execution_keys: torch.Tensor,
        execution_values: torch.Tensor,
        prefix_length: torch.Tensor,
        counts: torch.Tensor,
        max_prefix: int,
    ) -> None:
        start = int(prefix_length.item())
        assert 0 <= start < max_prefix <= execution_keys.shape[1]
        execution_keys[:, start : start + 1].copy_(current_keys)
        execution_values[:, start : start + 1].copy_(current_values)
        counts.add_(1)
        prefix_length.add_(1)
        self.calls.append(start)


def _make_workspace(*, groups: int = 2, static_tokens: int = 3, max_recent: int = 2, head_dim: int = 4) -> DecodeWorkspace:
    stride = static_tokens + max_recent + 4
    ek = torch.zeros((groups, stride, 1, head_dim), dtype=torch.bfloat16)
    ev = torch.zeros((groups, stride, 1, head_dim), dtype=torch.bfloat16)
    ek[:, :static_tokens] = 7.0
    ev[:, :static_tokens] = -7.0
    return DecodeWorkspace(
        execution_keys=ek,
        execution_values=ev,
        valid_lengths=torch.zeros(groups, dtype=torch.int32),
        similarity=torch.empty((groups, 2), dtype=torch.float32),
        selected_clusters=torch.empty((groups, 1), dtype=torch.int64),
        source_offsets=torch.empty((groups, 1), dtype=torch.int32),
        copy_sizes=torch.empty((groups, 1), dtype=torch.int32),
        destination_offsets=torch.empty((groups, 1), dtype=torch.int32),
        copy_counts=torch.empty((groups,), dtype=torch.int32),
        static_length=torch.tensor(static_tokens, dtype=torch.int32),
        prefix_length=torch.tensor(static_tokens, dtype=torch.int32),
        recent_counts=torch.zeros(groups, dtype=torch.int32),
        max_recent_tokens=max_recent,
        max_prefix_tokens=static_tokens + max_recent,
        retrieval_budget_tokens=4,
        selection_scratch=torch.empty((2, groups, 2), dtype=torch.int64),
        prompt_budgets=torch.full((groups,), 4, dtype=torch.int32),
        probe_limits=torch.full((groups,), 1, dtype=torch.int32),
    )


def test_append_recent_writes_inplace_after_static_and_preserves_prefix():
    ws = _make_workspace(groups=2, static_tokens=3, max_recent=2, head_dim=4)
    assert not hasattr(ws, "recent_keys")
    assert not hasattr(ws, "recent_values")
    assert not hasattr(ws, "copy_recent_to_execution")
    ops = _FakeInplaceOps()

    k0 = torch.full((1, 1, 2, 4), 1.0, dtype=torch.bfloat16)
    v0 = torch.full((1, 1, 2, 4), -1.0, dtype=torch.bfloat16)
    k1 = torch.full((1, 1, 2, 4), 2.0, dtype=torch.bfloat16)
    v1 = torch.full((1, 1, 2, 4), -2.0, dtype=torch.bfloat16)

    ws.append_recent(k0, v0, ops)
    ws.append_recent(k1, v1, ops)

    assert ops.calls == [3, 4]
    assert int(ws.static_length.item()) == 3
    assert int(ws.prefix_length.item()) == 5
    assert ws.recent_length == 2
    assert ws.recent_counts.tolist() == [2, 2]
    assert torch.all(ws.execution_keys[:, :3] == 7.0)
    assert torch.all(ws.execution_values[:, :3] == -7.0)
    assert torch.all(ws.execution_keys[:, 3:4] == 1.0)
    assert torch.all(ws.execution_values[:, 3:4] == -1.0)
    assert torch.all(ws.execution_keys[:, 4:5] == 2.0)
    assert torch.all(ws.execution_values[:, 4:5] == -2.0)

    with pytest.raises(RuntimeError, match="full"):
        ws.append_recent(k1, v1, ops)


def test_warm_cache_rewinds_prefix_length_and_recent_state():
    from types import SimpleNamespace
    from adaptive_imi.attention.adaptive_imi import AdaptiveIMIAttentionBackend

    ws = _make_workspace(groups=2, static_tokens=3, max_recent=2, head_dim=4)
    ops = _FakeInplaceOps()

    def _fake_decode_step(query, key, value, *, layer_idx, session):
        ws.append_recent(key, value, ops)

    backend = SimpleNamespace(decode_step=_fake_decode_step)
    session = SimpleNamespace(
        last_prompt_query={0: torch.zeros((1, 1, 2, 4), dtype=torch.bfloat16)},
        cache=SimpleNamespace(model_config=SimpleNamespace(num_key_value_heads=2)),
    )
    workspace = SimpleNamespace(base=ws)

    AdaptiveIMIAttentionBackend._warm_cache(backend, session, 0, workspace)

    assert ops.calls == [3]
    assert int(ws.prefix_length.item()) == 3
    assert ws.recent_counts.tolist() == [0, 0]
    assert ws.recent_length == 0

    real_k = torch.full((1, 1, 2, 4), 5.0, dtype=torch.bfloat16)
    real_v = torch.full((1, 1, 2, 4), -5.0, dtype=torch.bfloat16)
    ws.append_recent(real_k, real_v, ops)
    assert ops.calls == [3, 3]
    assert int(ws.prefix_length.item()) == 4
    assert torch.all(ws.execution_keys[:, 3:4] == 5.0)
    assert torch.all(ws.execution_values[:, 3:4] == -5.0)
