"""Small, deterministic partition helpers for the first GPU builder path."""

from pathlib import Path
import json
from typing import Any


def load_partition_spec(
    path: str | Path,
    *,
    layer_idx: int,
    layer_count: int,
    kv_heads: int,
    head_dim: int,
) -> dict[str, Any]:
    """Load one layer's learned partition without importing legacy code."""
    source = Path(path).expanduser()
    with source.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if isinstance(payload, dict) and "layers" in payload:
        layers = payload["layers"]
    elif isinstance(payload, list):
        layers = payload
    else:
        layers = [payload]
    if len(layers) != layer_count:
        raise ValueError(
            f"partition metadata contains {len(layers)} layers, expected {layer_count}"
        )
    spec = dict(layers[layer_idx])
    validate_partition_spec(spec, kv_heads=kv_heads, head_dim=head_dim)
    return spec


def build_sequential_rope_partition(*, kv_heads: int, head_dim: int) -> dict[str, Any]:
    """Build the same deterministic RoPE-pair partition used by the old path."""
    if head_dim % 2 != 0 or head_dim // 2 < 8:
        raise ValueError(
            "sequential_rope_pairs requires an even head_dim with at least eight RoPE pairs"
        )
    pair_count = head_dim // 2
    base, remainder = divmod(pair_count, 8)
    groups = []
    cursor = 0
    for group_idx in range(8):
        width = base + int(group_idx < remainder)
        groups.append(list(range(cursor, cursor + width)))
        cursor += width
    return {
        "enabled": True,
        "layout": "sequential_rope_pairs",
        "subspace_parts": 8,
        "M": 8,
        "heads": {
            str(head_idx): {"groups": [list(group) for group in groups]}
            for head_idx in range(kv_heads)
        },
    }


def validate_partition_spec(
    spec: dict[str, Any],
    *,
    kv_heads: int,
    head_dim: int,
) -> None:
    heads = spec.get("heads")
    if not isinstance(heads, dict):
        raise ValueError("partition spec must contain a heads mapping")
    if len(heads) < kv_heads:
        raise ValueError("partition spec does not contain every KV head")
    if head_dim % 2 != 0:
        raise ValueError("AdaptiveIMI RoPE-pair partition requires even head_dim")
    half = head_dim // 2
    for head_idx in range(kv_heads):
        head = heads.get(str(head_idx))
        if not isinstance(head, dict) or not isinstance(head.get("groups"), list):
            raise ValueError(f"partition spec is missing groups for KV head {head_idx}")
        groups = head["groups"]
        if len(groups) != 8:
            raise ValueError("the native hybrid builder requires exactly eight subspaces")
        seen: set[int] = set()
        for group in groups:
            if not isinstance(group, list) or not group:
                raise ValueError("partition subspaces must be non-empty lists")
            for pair in group:
                pair = int(pair)
                if pair < 0 or pair >= half or pair in seen:
                    raise ValueError("partition pair ids must be unique and in range")
                seen.add(pair)
        if len(seen) != half:
            raise ValueError(f"partition for KV head {head_idx} does not cover all RoPE pairs")


def choose_k_values(
    spec: dict[str, Any],
    *,
    token_count: int,
    target_cluster_size: int,
    policy: str = "legacy",
) -> tuple[int, ...]:
    """Choose balanced eight-way k values without a Python clustering fallback."""
    if policy not in {"legacy", "adaptive"}:
        raise ValueError("invalid k policy")
    if token_count <= 0 or target_cluster_size <= 0:
        raise ValueError("token_count and target_cluster_size must be positive")
    explicit = spec.get("k_values") or spec.get("K")
    if explicit is not None:
        values = tuple(int(value) for value in explicit)
        if len(values) != 8 or any(value <= 0 for value in values):
            raise ValueError("k_values must contain eight positive values")
        return values
    if policy == "adaptive":
        target = (token_count + target_cluster_size - 1) // target_cluster_size
        base = 1
        while (base + 1) ** 8 < target:
            base += 1
        for high_count in range(9):
            if (base + 1) ** high_count * base ** (8 - high_count) >= target:
                return (base + 1,) * high_count + (base,) * (8 - high_count)
        raise RuntimeError("unable to select adaptive k")
    target = max(float(token_count) / max(int(target_cluster_size), 1), 1.0)
    base = min(3, max(int(token_count), 1))
    while True:
        if float(base**8) > target or base >= token_count:
            return (base,) * 8
        high = min(base + 1, token_count)
        for high_count in range(1, 9):
            if float((high**high_count) * (base ** (8 - high_count))) > target:
                return (high,) * high_count + (base,) * (8 - high_count)
        base = high
