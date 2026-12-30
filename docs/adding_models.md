# Add a model adapter

[Installation](installation.md) · [Plugin loading](../examples/plugins/README.md) · [Dataset adapters](adding_datasets.md)

Check `python -m adaptive_imi.benchmarks --list-models` first. A new checkpoint
with an already supported architecture and compatible attention usually only needs
a new `--model` path. To add an architecture, use its Hugging Face
`config.model_type` as the registration key.

## Try a compatible decoder

The [complete example](../examples/plugins/dense_mistral.py) registers a
full-context Mistral adapter. From a source checkout with the model dependencies
installed, use a local dense checkpoint with `sliding_window` set to null by
its publisher. Do not disable a model's sliding window to force compatibility.

```bash
python -m adaptive_imi.benchmarks --plugin examples.plugins.dense_mistral --list-models
python -m examples.basic_generate --plugin examples.plugins.dense_mistral \
  --model "$MODEL" --devices 0 --batch-size 2 --method full "$PROMPT_A" "$PROMPT_B"
```

The plugin is a template for standard layers. Validate each checkpoint variant
before relying on its output. To use it outside this checkout, copy the single
Python file into your own importable package and supply the new module name.

## Decide what to implement

1. Load configuration and tokenizer in the parent without allocating CUDA tensors.
   Multi-GPU evaluation uses `AutoConfig` and `AutoTokenizer` before constructing
   workers. If needed, register custom Transformers classes inside the same hook.
2. For standard pre-norm decoder layers with separate Q/K/V projections, SiLU MLP,
   compatible rotary embeddings and sequential residuals, subclass
   [StandardDecoderAdapter](../adaptive_imi/models/standard_decoder.py). Set
   `model_types` and override `normalize_qk` if the architecture requires it.
   The base class imports `apply_rotary_pos_emb` from the architecture's
   Transformers modeling module. Check shapes, scaling, biases and layer order.
3. Otherwise implement [ModelAdapter](../adaptive_imi/models/base.py) and
   `from_pretrained(model_path, *, tokenizer, dtype, device, **kwargs)`.
   Expose the tokenizer and model configuration. Implement encode, decode,
   embedding, one layer forward, final logits and sampling. The layer calls
   the supplied attention operation after positional encoding. Keep cache
   management in the backend.
4. Advertise only supported [capabilities](../adaptive_imi/models/capabilities.py).
   The current backend requires explicit KV with equal key/value dimensions
   in batch, token, head, dimension order. Chunked prefill needs adapter support.
   Set `inference.prefill_chunk_size` to null in JSON for an unchunked adapter.
   Enable graph decode only for capture-safe operations. Sliding windows, MLA
   and quantized checkpoints require dedicated support.
5. In the module's no-argument `register()` hook call
   `ModelRegistry.register("model_type")(MyAdapter)`. Use the real type string.
   A plugin cannot replace an existing model registration.

## Test before distribution

Compare greedy Full Attention tokens and logits with the reference model using
identical input IDs, dtype and generation settings. Test short prompts, sparse
lengths, EOS, mixed lengths and a partial last batch. Check the same IDs on one
and multiple devices. Standard adapters can batch raw text by exact token length.
For other adapters use prepared token rows or implement equivalent handling.
Each device holds one complete replica. No single request is split across GPUs.

Run `python -m pytest -q -rs tests/test_plugins.py` in the source tree. The
example tests use a small local model to check registration and dispatch.
A skipped two-device test means physical multi-GPU validation is outstanding.
Measure quality separately with the [evaluation guide](evaluation.md).
