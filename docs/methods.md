# Integrating an attention method

[Overview](../README.md) · [Installation](installation.md) · [Evaluation](evaluation.md)

Use an attention backend when changing KV layout, indexing, retrieval or attention computation. The model adapter owns projections, normalization and RoPE. The engine owns the generation loop and sampling. Dataset adapters own prompts and metrics.

## Register a method

This runnable wiring example delegates to Full Attention. It demonstrates registration and configuration validation without introducing a new algorithm. Run it once per Python process.

```python
from dataclasses import dataclass
from adaptive_imi.attention.full import FullAttentionBackend
from adaptive_imi.attention.registry import create_backend, register_backend
from adaptive_imi.kernels.provider import NativeCudaKernelProvider

@dataclass(frozen=True)
class ReferenceConfig:
    label: str = "dense_reference"

def make_reference(*, kernel_provider, config=None):
    cfg = config or ReferenceConfig()
    if not cfg.label:
        raise ValueError("label is required")
    return FullAttentionBackend(kernel_provider=kernel_provider)

register_backend("example_dense", make_reference, config_type=ReferenceConfig)
backend = create_backend("example_dense", config=ReferenceConfig(),
                         kernel_provider=NativeCudaKernelProvider())
assert isinstance(backend, FullAttentionBackend)
```

To run the registered name, replace the two backend options in the [generation example](../README.md#how-inference-works) with `attention_backend="example_dense", method_config=ReferenceConfig()` after registration. For a one-off instance use `backend=backend` alone.

- Import your registration module in each process before constructing the LLM. Names must be unique. `full` and `adaptive_imi` are reserved.
- The [registry](../adaptive_imi/attention/registry.py) passes `config` only when supplied. Support omission explicitly or reject it in your factory. Use `accepts_config=False` to reject non-null configuration.
- `method_config` and `imi_config` are aliases. Supply at most one. Instance injection excludes both, `attention_backend` and `kernel_provider`.
- Keep method code and tests separate. Do not modify AdaptiveIMI's protected CUDA, cache or index implementations to route another method.

## Implement the session contract

Follow [AttentionBackend](../adaptive_imi/attention/base.py) and [FullAttentionBackend](../adaptive_imi/attention/full.py). Allocate mutable state per request. A backend can outlive multiple sessions.

| Hook | Required behavior |
|---|---|
| `create_session(model_config, request)` | Validate capacity and device. Return an opaque state and unwind partial allocation on failure. |
| `forward_prefill(query, key, value, *, layer_idx, session)` | Store prompt KV for this layer and return causal attention output. |
| `finalize_prefill(session)` | Publish the completed index or establish stream dependencies before decode reads it. |
| `prepare_decode(session)` | Prepare workspaces and stable buffers needed by decode. |
| `forward_decode(query, key, value, *, layer_idx, session)` | Incorporate the current KV exactly once and attend only to visible history. |
| `close_session(session)` | Release request state, including outstanding work and pooled resources, on completion or error. |

Q, K and V have axes `[batch, tokens, heads, head_dim]`. K and V share the KV head count. Q may have more heads under GQA. Return the query layout on the same device and dtype. Preserve layer and row identity.

Declare `capabilities` using `AttentionBackendCapabilities`. Start with `graph_decode=False` and `chunked_prefill=False`. Omit `prefill_chunk_size` until chunking is supported. For chunking implement `forward_prefill_chunk(query, key, value, *, layer_idx, session, start, end, total)` and preserve previous chunks. Only enable graph decode after validating stable addresses, replay-safe state updates and absence of host synchronization in capture. Test equal-length batches first. Joint decode needs separate validation.

## Acceptance checks

```bash
python -m tools.protect check
python -m pytest -q tests/test_public_backend_selection.py tests/test_method_boundaries.py tests/test_engine_and_registry_contracts.py
```

Add method-specific tests for incorrect config types, independent concurrent sessions, exception cleanup, causal masking, grouped query heads, short prompts and boundary lengths. Compare against dense outputs on identical inputs when all KV are visible. Verify graph replay and chunked prefill separately if advertised.

Python registration does not extend the [benchmark configuration schema](../adaptive_imi/benchmarks/config.py). Its CLI accepts `full` and `adaptive_imi`. The [evaluation suite](../tools/eval_suite/README.md) has a separate fixed set of comparison methods. For a custom evaluation harness preserve prepared IDs, scoring, stopping rules and a method-specific identity including code and parameters.
