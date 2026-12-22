"""Request-level stopping; text checks require host tokenization."""

import torch


class StopTracker:
    """Checks EOS/stop strings without blocking the decode loop on CUDA.

    On CUDA each token is copied to pinned memory asynchronously and examined
    once its copy has completed, so the engine may run a few steps past the
    stopping point. ``tokens``/``text`` never include that overrun.
    """

    def __init__(self, model, params, batch_size, *, on_token=None):
        self.model = model
        self.params = params
        self.on_token = on_token
        self.tokens = [[] for _ in range(batch_size)]
        self.text = [None] * batch_size
        self.finished = [False] * batch_size
        self.eos = set()
        if not params.ignore_eos:
            tokenizer = getattr(model, "tokenizer", None)
            config = getattr(getattr(model, "model", None), "generation_config", None)
            for source in (tokenizer, config, getattr(model, "config", None)):
                value = getattr(source, "eos_token_id", None)
                if value is not None:
                    self.eos.update(value if isinstance(value, (list, tuple)) else [value])
        self.enabled = bool(self.eos or params.stop or on_token is not None)
        # A stop string of n characters ends within the last 4n tokens unless
        # tokens decode to nothing: one character is at most four byte tokens.
        self._window = 4 * max(map(len, params.stop)) + 8 if params.stop else 0
        self._host = None
        self._events = []
        self._checked = 0

    def update(self, next_token):
        if not self.enabled:
            return False
        if not next_token.is_cuda:
            self._check(next_token.flatten().tolist())
            return all(self.finished)
        if self._host is None:
            self._host = torch.empty((self.params.max_tokens, len(self.tokens)),
                                     dtype=torch.long, pin_memory=True)
        self._host[len(self._events)].copy_(next_token.flatten(), non_blocking=True)
        event = torch.cuda.Event()
        event.record(torch.cuda.current_stream(next_token.device))
        self._events.append(event)
        self._drain(wait=False)
        return all(self.finished)

    def flush(self):
        """Wait for every token queued so far and invoke callbacks."""
        self._drain(wait=True)
        return all(self.finished)

    def finish(self):
        """Examine every token not yet checked; call once after the decode loop."""
        self._drain(wait=True)

    def _drain(self, wait):
        while self._checked < len(self._events) and not all(self.finished):
            event = self._events[self._checked]
            if wait:
                event.synchronize()
            elif not event.query():
                return
            self._check(self._host[self._checked].tolist())
            self._checked += 1

    def _check(self, step_tokens):
        for row, token in enumerate(step_tokens):
            if self.finished[row]:
                continue
            self.tokens[row].append(token)
            if token in self.eos:
                self.finished[row] = True
            # Decode only the tail per step; the full text is needed once, to truncate.
            if self.params.stop and self._matches(self.tokens[row][-self._window:]):
                matches = self._matches(self.tokens[row])
                if matches:
                    self.text[row] = matches[1][:min(matches[0])]
                    self.finished[row] = True
            # Include the terminating token, like CompletionOutput.token_ids.
            # Overrun tokens for an already finished row never reach this point.
            if self.on_token is not None:
                self.on_token(row, token)

    def _matches(self, tokens):
        text = self.model.decode(torch.tensor([tokens], dtype=torch.long))[0]
        found = [text.find(stop) for stop in self.params.stop if stop in text]
        return (found, text) if found else None
