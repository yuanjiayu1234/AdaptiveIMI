"""Small offline inference engine.

The engine owns request-level control flow. It should not know how an index is
built or how pages are gathered; those concerns belong to the attention backend
and KV cache.
"""

from contextlib import ExitStack
from typing import Any, Callable, Optional, Sequence

import torch

from ..models.base import ModelAdapter
from ..attention.base import AttentionBackend
from ..api.outputs import CompletionOutput, RequestOutput
from ..api.sampling_params import SamplingParams
from ..config.request import RequestContext
from ..protected.integrity import verify_runtime_methods
from .decode_loop import DecodeLoop
from .stopping import StopTracker


def resolve_decode_capture(
    *,
    capture_decode: bool,
    device: str,
    model_capabilities: Any,
    attention_backend: Any,
) -> bool:
    """Decide whether decode runs inside a captured CUDA Graph.

    Pure decision helper with no CUDA allocation so CPU tests can cover all
    model/backend capability combinations. Unknown backends without an explicit
    ``capabilities`` attribute are NOT implicitly assumed to support CUDA Graph
    capture.
    """
    if not capture_decode or torch.device(device).type != "cuda":
        return False
    backend_capabilities = getattr(attention_backend, "capabilities", None)
    if backend_capabilities is None or not backend_capabilities.graph_decode:
        return False
    if not model_capabilities.graph_decode:
        raise NotImplementedError(
            "model adapter does not support captured decode: its layer forward must be "
            "expressible as one CUDA Graph (ModelCapabilities.graph_decode)"
        )
    return True


def _validate_chunked_prefill(
    prefill_chunk_size: Optional[int],
    model_capabilities: Any,
    attention_backend: Any,
) -> None:
    if prefill_chunk_size is None:
        return
    if type(prefill_chunk_size) is not int or prefill_chunk_size <= 0:
        raise ValueError("prefill_chunk_size must be positive")
    backend_capabilities = getattr(attention_backend, "capabilities", None)
    if not model_capabilities.chunked_prefill:
        raise NotImplementedError("model adapter does not support chunked prefill")
    if backend_capabilities is not None and not backend_capabilities.chunked_prefill:
        raise NotImplementedError("attention backend does not support chunked prefill")


class InferenceEngine:
    """Coordinates tokenization, prefill, decode and output assembly."""

    def __init__(
        self,
        model: ModelAdapter,
        attention_backend: AttentionBackend,
        *,
        tokenizer: Any,
        max_model_len: Optional[int] = None,
        prefill_chunk_size: Optional[int] = None,
        device: str = "cuda",
        joint_decode: bool = False,
    ) -> None:
        # TODO: Store stable dependencies and create request/session state.
        from ..models.capabilities import ModelCapabilities
        self.capabilities = getattr(model, "capabilities", None) or ModelCapabilities.from_legacy_config(model.config)
        self.capabilities.payload.require_explicit_kv()
        _validate_chunked_prefill(prefill_chunk_size, self.capabilities, attention_backend)
        self.prefill_chunk_size = prefill_chunk_size
        # Decode replays one captured CUDA Graph per token. Tests with host-scripted
        # adapters and profilers that need per-kernel attribution clear this to run
        # the same step body uncaptured; it is not a serving configuration.
        self.capture_decode = True
        self.joint_decode = joint_decode
        self.model = model
        self.attention_backend = attention_backend
        self.tokenizer = tokenizer
        self.max_model_len = max_model_len
        self.device = device

    @classmethod
    def placeholder(cls, **kwargs: Any) -> "InferenceEngine":
        """Temporary construction hook used by the skeleton public API."""
        # TODO: Replace with ModelRegistry and AttentionBackendRegistry lookup.
        return cls.__new__(cls)

    @torch.inference_mode()
    def generate(
        self,
        prompts: str | Sequence[str],
        sampling_params: SamplingParams,
        *,
        on_token: Callable[[int, int], None] | None = None,
    ) -> list[RequestOutput]:
        """Run offline generation for one or more prompts.

        Chunked prefill advances an equal-length static batch together.
        Each row retains its position through prefill and decode.
        """
        sampling_params.validate()
        if on_token is not None and not callable(on_token):
            raise TypeError('on_token must be callable or None')
        prompt_list = [prompts] if isinstance(prompts, str) else list(prompts)
        if not prompt_list or any(not isinstance(prompt, str) for prompt in prompt_list):
            raise ValueError("prompts must be a non-empty string or sequence of strings")

        if self.supports_row_encoding:
            return self.generate_rows(prompt_list, self.model.encode_rows(prompt_list),
                                      sampling_params, on_token=on_token)
        return self._generate_batch(prompt_list, self.model.encode(prompt_list), sampling_params, on_token)

    @property
    def supports_row_encoding(self):
        # Prepared benchmark adapters may delegate attributes but override encode.
        from ..models.standard_decoder import StandardDecoderAdapter
        return getattr(type(self.model), "encode", None) is StandardDecoderAdapter.encode

    @torch.inference_mode()
    def generate_rows(self, prompts, rows, sampling_params, *, on_token=None):
        """Schedule exact lengths without adding padding to attention or the index."""
        if not rows or len(rows) != len(prompts) or any(not row for row in rows):
            raise ValueError("expected a nonempty token row per prompt")
        groups = {}
        for index, row in enumerate(rows):
            groups.setdefault(len(row), []).append(index)
        if len(groups) == 1:
            ids = torch.tensor(rows, device=self.device, dtype=torch.long)
            return self._generate_batch(prompts, ids, sampling_params, on_token)
        for limit in (self.max_model_len, getattr(self.model.config, "max_position_embeddings", None)):
            if limit is not None and max(groups) + sampling_params.max_tokens > limit:
                raise ValueError("requested tokens exceed model length limit")
        if getattr(self, "joint_decode", False) and sampling_params.max_tokens > 1:
            return self._generate_joint(prompts, rows, groups, sampling_params, on_token)
        results = [None] * len(rows)
        for indices in groups.values():
            ids = torch.tensor([rows[i] for i in indices], device=self.device, dtype=torch.long)
            callback = None
            if on_token is not None:
                def callback(local, token, mapping=indices):
                    on_token(mapping[local], token)
            batch = self._generate_batch([prompts[i] for i in indices], ids, sampling_params, callback)
            for index, result in zip(indices, batch, strict=True):
                results[index] = result
        return results

    def _generate_batch(self, prompt_list, input_ids, sampling_params, on_token):
        if not isinstance(input_ids, torch.Tensor) or input_ids.ndim != 2:
            raise TypeError("ModelAdapter.encode() must return a rank-2 token tensor")
        batch_size, prompt_width = input_ids.shape
        if batch_size != len(prompt_list):
            raise ValueError(
                "ModelAdapter.encode() batch dimension does not match prompts: "
                f"{batch_size} != {len(prompt_list)}"
            )

        length_fn = getattr(self.model, "input_lengths", None)
        input_lengths = (
            [int(value) for value in length_fn(input_ids)]
            if callable(length_fn)
            else [int(prompt_width)] * int(batch_size)
        )
        if len(input_lengths) != batch_size:
            raise ValueError("ModelAdapter.input_lengths() must return one length per sequence")
        input_ids = input_ids.to(device=self.device)

        model_limit = getattr(self.model.config, "max_position_embeddings", None)
        if self.max_model_len is not None:
            if self.max_model_len <= 0:
                raise ValueError("max_model_len must be positive")
            if model_limit is not None and self.max_model_len > model_limit:
                raise ValueError("max_model_len exceeds model max_position_embeddings")
        required_length = max(input_lengths) + sampling_params.max_tokens
        if model_limit is not None and required_length > model_limit:
            raise ValueError("requested tokens exceed model max_position_embeddings")
        max_model_len = int(self.max_model_len if self.max_model_len is not None else required_length)
        request = RequestContext(
            batch_size=int(batch_size),
            input_lengths=tuple(input_lengths),
            max_model_len=max_model_len,
            max_new_tokens=sampling_params.max_tokens,
            device=self.device,
        )
        request.validate()

        tracker = StopTracker(self.model, sampling_params, batch_size, on_token=on_token)
        if self.prefill_chunk_size is not None:
            _validate_chunked_prefill(self.prefill_chunk_size, self.capabilities, self.attention_backend)
            if any(length != prompt_width for length in input_lengths):
                raise ValueError("chunked prefill requires equal-length prompts without padding")
            if not callable(getattr(self.attention_backend, "forward_prefill_chunk", None)):
                raise NotImplementedError("attention backend does not support chunked prefill")
        capture = resolve_decode_capture(
            capture_decode=self.capture_decode,
            device=self.device,
            model_capabilities=self.capabilities,
            attention_backend=self.attention_backend,
        )
        verify_runtime_methods(self.attention_backend)
        session = self.attention_backend.create_session(self.model.config, request)
        attention = self._make_attention_op(session)
        try:
            logits = self._prefill_logits(session, input_ids, attention)
            phase_observer = getattr(session, "phase_observer", None)
            sample = self._make_sampler(sampling_params, session, batch_size)
            next_token = sample(logits)
            del logits
            all_finished = tracker.update(next_token)
            if on_token is not None:
                all_finished = tracker.flush()
            if phase_observer is not None:
                phase_observer.mark("first_token_end")

            if sampling_params.max_tokens == 1 or all_finished:
                tracker.finish()
                if phase_observer is not None:
                    phase_observer.mark("decode_loop_end")
                generated_ids = next_token
            else:
                self.attention_backend.finalize_prefill(session)
                self.attention_backend.prepare_decode(session)

                generated_ids = self._decode((session,), attention, sample, next_token,
                                             input_lengths, sampling_params, tracker, capture, phase_observer)
            decoded = self.model.decode(generated_ids)
            generated = generated_ids.cpu().tolist()
        finally:
            self.attention_backend.close_session(session)

        return self._outputs(prompt_list, input_ids.detach().cpu().tolist(), tracker, generated, decoded)

    def _outputs(self, prompt_list, prompt_token_ids, tracker, generated, decoded):
        if tracker.enabled:
            generated = tracker.tokens
            decoded = [
                tracker.text[row] if tracker.text[row] is not None else self.model.decode(
                    torch.tensor([ids], dtype=torch.long, device=self.device)
                )[0]
                for row, ids in enumerate(generated)
            ]
        return [
            RequestOutput(
                prompt=prompt,
                prompt_token_ids=prompt_token_ids[row],
                outputs=[
                    CompletionOutput(
                        text=decoded[row],
                        token_ids=generated[row],
                        finish_reason="stop" if tracker.finished[row] else "length",
                    )
                ],
            )
            for row, prompt in enumerate(prompt_list)
        ]

    def _prefill_logits(self, session, input_ids, attention):
        batch_size, prompt_width = input_ids.shape
        hidden = self.model.embed(input_ids)
        positions = torch.arange(prompt_width, device=input_ids.device).view(1, -1)
        positions = positions.expand(batch_size, -1)
        for layer_idx in range(self.model.config.num_layers):
            if self.prefill_chunk_size is not None:
                from .chunked_prefill import run_chunked_layer
                hidden = run_chunked_layer(self.model, self.attention_backend, session,
                                           layer_idx, hidden, positions, self.prefill_chunk_size)
            else:
                hidden = self.model.layer_forward(
                    layer_idx,
                    hidden,
                    positions,
                    attention,
                    prefill=True,
                )

            after_layer = getattr(self.attention_backend, "after_prefill_layer", None)
            if after_layer is not None:
                after_layer(session)

        # Only the last position is needed; drop the full-prompt hidden state
        # and logits before decode buffers are sized against free memory.
        return self.model.final_logits(hidden)

    def _decode(self, sessions, attention, sample, next_token, input_lengths, sampling_params,
                tracker, capture, phase_observer=None):
        all_finished = False
        loop = None
        try:
            # The first token comes from prefill logits; every later token is
            # one step of the device-side decode loop.
            loop = DecodeLoop(self.model, attention, sample, next_token, input_lengths,
                              sampling_params.max_tokens, capture=capture)
            after_decode_step = getattr(self.attention_backend, "after_decode_step", None)
            with loop.stream():
                for decode_idx in range(1, sampling_params.max_tokens):
                    if all_finished:
                        break
                    all_finished = tracker.update(loop.step())
                    if after_decode_step is not None:
                        for session in sessions:
                            after_decode_step(session)
                    if decode_idx == 1:
                        if phase_observer is not None:
                            phase_observer.mark("first_decode_end")
                        if decode_idx + 1 < sampling_params.max_tokens and loop.capture() \
                                and phase_observer is not None:
                            phase_observer.mark("decode_capture_end")
                tracker.finish()
                if phase_observer is not None:
                    phase_observer.mark("decode_loop_end")
            generated_ids = loop.generated[:, :loop.steps + 1]
            return generated_ids
        finally:
            if loop is not None:
                loop.close()

    def _generate_joint(self, prompts, rows, groups, params, on_token):
        """Keep a cache per length, batching projections and MLP across lengths."""
        backend = self.attention_backend
        if params.temperature != 0:
            raise ValueError("joint_decode requires greedy sampling")
        limit = getattr(self.model.config, "max_position_embeddings", None)
        if self.max_model_len is not None and limit is not None and self.max_model_len > limit:
            raise ValueError("max_model_len exceeds model max_position_embeddings")
        capture = resolve_decode_capture(capture_decode=self.capture_decode, device=self.device,
            model_capabilities=self.capabilities, attention_backend=backend)
        verify_runtime_methods(backend)
        order = [i for indices in groups.values() for i in indices]
        lengths = [len(rows[i]) for i in order]
        callback = None if on_token is None else lambda i, t: on_token(order[i], t)
        tracker = StopTracker(self.model, params, len(rows), on_token=callback)
        sessions, parts, first = [], [], []
        with ExitStack() as stack:
            offset = 0
            for length, indices in groups.items():
                size = len(indices)
                request = RequestContext(size, (length,) * size, self.max_model_len or length + params.max_tokens,
                                         params.max_tokens, self.device)
                request.validate()
                session = backend.create_session(self.model.config, request)
                stack.callback(backend.close_session, session)
                sessions.append(session)
                ids = torch.tensor([rows[i] for i in indices], device=self.device, dtype=torch.long)
                logits = self._prefill_logits(session, ids, self._make_attention_op(session))
                first.append(self._make_sampler(params, session, size)(logits))
                del logits
                backend.finalize_prefill(session)
                parts.append((session, slice(offset, offset + size)))
                offset += size

            def attention(query, key, value, *, layer_idx, prefill):
                if prefill:
                    raise RuntimeError("joint attention is decode only")
                return torch.cat([backend.forward_decode(query[part], key[part], value[part],
                                  layer_idx=layer_idx, session=session) for session, part in parts], dim=0)

            token = torch.cat(first)
            finished = tracker.update(token)
            if on_token is not None:
                finished = tracker.flush()
            if finished:
                tracker.finish()
                generated = token
            else:
                prepare_joint = getattr(backend, "prepare_joint_decode", None)
                if prepare_joint is not None:
                    prepare_joint(sessions)
                else:
                    for session in sessions:
                        backend.prepare_decode(session)
                sample = self._make_sampler(params, sessions[0], len(rows))
                generated = self._decode(sessions, attention, sample, token, lengths, params, tracker, capture)
            outputs = self._outputs([prompts[i] for i in order], [rows[i] for i in order], tracker,
                                    generated.cpu().tolist(), self.model.decode(generated))
        results = [None] * len(rows)
        for i, output in zip(order, outputs, strict=True):
            results[i] = output
        return results

    @staticmethod
    def _normalize_next_token(next_token: Any, batch_size: int) -> torch.Tensor:
        """Normalize adapter sampling output to ``[batch, 1]`` token IDs."""
        if not isinstance(next_token, torch.Tensor):
            raise TypeError("ModelAdapter.sample() must return a torch.Tensor")
        if next_token.ndim == 1:
            next_token = next_token.view(-1, 1)
        if next_token.ndim != 2 or tuple(next_token.shape) != (batch_size, 1):
            raise ValueError(
                "ModelAdapter.sample() must return shape [batch, 1], "
                f"got {tuple(next_token.shape)}"
            )
        return next_token.to(dtype=torch.long)

    def _make_sampler(self, params, session, batch_size):
        """Build ``logits -> [batch, 1] token`` with all of its state on the device.

        The decode loop captures this call, so nothing here may depend on a
        host value that changes between tokens. Random sampling is keyed by a
        device seed that the sampler itself advances.
        """
        kernels = getattr(session, "kernels", None)
        if params.temperature > 0 and kernels is not None:
            # Drawn from the host generator once so torch.manual_seed still applies.
            # Each call gets its own seed, so calls never share random numbers no
            # matter how many a call consumes; rows are separated by the kernel.
            seed = torch.randint(0, 2**62, (1,), dtype=torch.int64).to(self.device)
            offset = torch.zeros_like(seed)

            def sample(logits):
                token = kernels.sampling.sample(logits, temperature=params.temperature,
                                                top_k=params.top_k, top_p=params.top_p,
                                                seed=seed, offset=offset)
                seed.add_(1)
                return self._normalize_next_token(token, batch_size)
            return sample
        return lambda logits: self._normalize_next_token(self.model.sample(logits, params), batch_size)

    def _make_attention_op(self, session: Any):
        """Build the callback captured by a model adapter layer forward.

        The callback keeps model adapters independent from backend and cache
        types. It remains batch-shaped even when execution is serialized.
        """
        def attention(query, key, value, *, layer_idx: int, prefill: bool):
            if prefill:
                return self.attention_backend.forward_prefill(
                    query,
                    key,
                    value,
                    layer_idx=layer_idx,
                    session=session,
                )
            return self.attention_backend.forward_decode(
                query,
                key,
                value,
                layer_idx=layer_idx,
                session=session,
            )

        return attention

    def _create_session(
        self,
        *,
        batch_size: int,
        input_lengths: list[int],
        max_new_tokens: int,
    ) -> Any:
        """Create a batch-aware backend session for one generation call."""
        request = RequestContext(
            batch_size=batch_size,
            input_lengths=tuple(input_lengths),
            max_model_len=int(self.max_model_len or 0),
            max_new_tokens=max_new_tokens,
            device=self.device,
        )
        return self.attention_backend.create_session(self.model.config, request)
