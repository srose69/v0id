"""A session over a server process (Go, Java): forward calls travel over stdin/stdout. Request: 4 x uint32 [n_tokens, pos0,
want_logits, quit] then n_tokens x uint32 ids. Response: vocab x float32 logits when asked for, else the four bytes "ok!!"."""
import os
import struct
import subprocess

import numpy as np

from .session import Session


class StdioSession(Session):
    def __init__(self, cfg, layout, argv, blob_path, package):
        super().__init__()
        self.capacity, self.chunk, self.vocab = cfg.context_len, 128, cfg.vocab_size
        self.layout, self.blob_path, self.package = layout, blob_path, package
        self.proc = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE)

    def _read(self, n):
        data = b''
        while len(data) < n:
            chunk = self.proc.stdout.read(n - len(data))
            if not chunk:
                raise RuntimeError('the server process stopped')
            data += chunk
        return data

    def _forward(self, ids, pos0, want_logits):
        ids = np.asarray(ids, np.uint32)
        self.proc.stdin.write(struct.pack('<4I', len(ids), pos0, int(want_logits), 0) + ids.tobytes())
        self.proc.stdin.flush()
        if want_logits:
            return np.frombuffer(self._read(4 * self.vocab), np.float32).copy()
        self._read(4)
        return np.empty(0, np.float32)

    def close(self):
        if self.proc.poll() is None:
            try:
                self.proc.stdin.write(struct.pack('<4I', 0, 0, 0, 1))
                self.proc.stdin.flush()
            except OSError:
                pass
            self.proc.wait(timeout=10)
        if os.path.exists(self.blob_path):
            os.remove(self.blob_path)

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
