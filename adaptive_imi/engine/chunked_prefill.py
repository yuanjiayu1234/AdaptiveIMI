"""Layer-first token chunks; model-specific math stays in the adapter."""
import torch


def run_chunked_layer(model, backend, session, layer_idx, hidden, positions, chunk_size):
    if positions.shape != hidden.shape[:2]:
        raise ValueError("positions must match the static batch and prompt width")
    output = torch.empty_like(hidden)
    total = hidden.shape[1]
    for start in range(0, total, chunk_size):
        end = min(start + chunk_size, total)
        def attention(query, key, value, *, layer_idx, prefill):
            if not prefill:
                raise RuntimeError('decode cannot enter chunked prefill callback')
            return backend.forward_prefill_chunk(
                query, key, value, layer_idx=layer_idx, session=session,
                start=start, end=end, total=total)
        output[:, start:end].copy_(model.layer_forward(
            layer_idx, hidden[:, start:end], positions[:, start:end], attention, prefill=True))
    return output
