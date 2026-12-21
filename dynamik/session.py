"""Backend-independent inference session: token cache, prefix reuse, chunked prefill."""
import numpy as np


class ContextFull(Exception):
    pass


class Session:
    """Subclasses implement ``_forward(ids, pos0, want_logits) -> logits | empty``.
    The KV cache is addressed by position, so truncating ``cached`` is enough to rewind."""
    capacity = 0          # positions available (the config's context_len)
    chunk = 128           # tokens per forward call

    def __init__(self):
        self.cached = []

    def reset(self):
        self.cached = []

    def run(self, ids, want_logits=True):
        """Process ids after the cached tokens (in chunks if longer than one forward call)."""
        ids = np.asarray(ids, np.int32)
        if len(self.cached) + len(ids) > self.capacity:
            raise ContextFull(f'context of {self.capacity} tokens is full')
        out = np.empty(0, np.float32)
        for start in range(0, len(ids), self.chunk):
            part = ids[start:start + self.chunk]
            out = self._forward(part, len(self.cached), want_logits and start + self.chunk >= len(ids))
            self.cached.extend(int(i) for i in part)
        return out

    def prefill(self, prompt):
        """Reuse the cached prefix shared with ``prompt``; logits after its last token."""
        common = 0
        for a, b in zip(self.cached, prompt):
            if a != b:
                break
            common += 1
        common = min(common, len(prompt) - 1)
        del self.cached[common:]
        todo = prompt[common:]
        for start in range(0, len(todo), self.chunk):
            last = start + self.chunk >= len(todo)
            logits = self.run(todo[start:start + self.chunk], last)
        return logits, common
