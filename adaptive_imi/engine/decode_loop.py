"""Autoregressive decode as one captured CUDA Graph per token."""
from contextlib import contextmanager

import torch


class DecodeLoop:
    """Runs one-token decode steps whose whole body lives on the device.

    A step embeds the current token, runs every layer, samples, and writes the
    result back as the next step's input, so nothing returns to the host
    between tokens. The first step executes normally, which initializes every
    kernel the body uses; the body is then captured once and replayed for all
    later tokens. Capturing records kernels without running them, but it does
    run the Python body, so host-side counters in the backend see one extra
    call and are not advanced by replays.

    ``capture=False`` runs the identical body uncaptured. CUDA Graphs do not
    exist on CPU, and a replay is opaque to profilers; it is not a serving path.

    Backends size their decode buffers for ``max_tokens`` and a replay bypasses
    their per-call checks, so the loop itself refuses to step past that bound.
    """

    def __init__(self, model, attention, sample, first_token, input_lengths, max_tokens, *, capture):
        device = first_token.device
        self.model = model
        self._attention = attention
        self._sample = sample
        self._layers = model.config.num_layers
        self.generated = torch.empty((first_token.shape[0], max_tokens), dtype=torch.long, device=device)
        self.generated[:, :1].copy_(first_token)
        # Device-side loop state: fixed addresses read and advanced by the graph.
        self.token = first_token.clone()
        self._position = torch.tensor(input_lengths, dtype=torch.long, device=device).view(-1, 1)
        self._cursor = torch.ones(1, dtype=torch.long, device=device)
        self.steps = 0
        self._max_steps = max_tokens - 1
        self._capture = capture
        self._graph = None
        self._stream = torch.cuda.Stream(device=device) if capture else None

    @contextmanager
    def stream(self):
        """Everything ordered with the steps must be submitted inside this scope.

        A graph replays on the stream that captured it, so the first step, the
        capture, the replays and any readback of ``token`` share one stream.
        """
        if self._stream is None:
            yield
            return
        outer = torch.cuda.current_stream(self.token.device)
        self._stream.wait_stream(outer)
        try:
            with torch.cuda.stream(self._stream):
                yield
        finally:
            outer.wait_stream(self._stream)

    def _body(self):
        hidden = self.model.embed(self.token)
        for layer in range(self._layers):
            hidden = self.model.layer_forward(layer, hidden, self._position, self._attention, prefill=False)
        following = self._sample(self.model.final_logits(hidden))
        self.generated.index_copy_(1, self._cursor, following)
        self.token.copy_(following)
        self._position.add_(1)
        self._cursor.add_(1)

    def step(self):
        """Advance one token; returns the buffer now holding it."""
        if self.steps >= self._max_steps:
            raise RuntimeError("decode loop already produced max_tokens tokens")
        if self._graph is not None:
            self._graph.replay()
        else:
            self._body()
        self.steps += 1
        return self.token

    def capture(self):
        """Record the step body; call after one executed step, inside ``stream()``."""
        if not self._capture or self._graph is not None:
            return False
        graph = torch.cuda.CUDAGraph()
        # ``torch.cuda.graph`` would first wait for the whole device and drop the
        # pinned host cache, which costs 15-230 ms per request and frees nothing
        # a graph needs. Returning unused device blocks is cheap and lets the
        # graph's private pool allocate when the device is nearly full. The
        # executed step may still be running; recording does not touch its data.
        torch.cuda.empty_cache()
        with torch.cuda.stream(self._stream):
            graph.capture_begin()
            try:
                self._body()
            finally:
                graph.capture_end()
        self._graph = graph
        return True

    def close(self):
        if self._graph is not None:
            self._stream.synchronize()
            self._graph.reset()
            self._graph = None
