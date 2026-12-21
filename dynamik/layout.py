"""One flat weight blob for the native backends (C++ / CUDA / Rust), described by a dict of
entries that the code generators turn into constants.

Matrices stay in their stored format: f32, f16, or NVFP4 (``q4``, repacked so that byte b of a
16-block holds element b in the low nibble and b+8 in the high nibble, plus a 256-entry factor
table per tensor). SwiMGLU masks are 1 bit per weight, laid out [row][mask][K/8 bytes].
Small and precision-critical tensors (norms, routers, mHC, the head's dense layer) are f32.
"""
import numpy as np

from models.rope import cos_sin_table
from .bundle import scale_table, tensor


class Blob:
    def __init__(self):
        self.parts, self.size = [], 0

    def add(self, array):
        array = np.ascontiguousarray(array)
        offset = (self.size + 63) // 64 * 64
        self.parts.append((offset, array.view(np.uint8).reshape(-1)))
        self.size = offset + array.nbytes
        return offset

    def build(self):
        out = np.zeros(self.size + 64, np.uint8)
        for offset, data in self.parts:
            out[offset:offset + data.size] = data
        return out


class Layout:
    def __init__(self, cfg, state, dense=False, fuse=False, scope=None):
        """dense=True stores every matrix as f32 (for backends that cannot decode f16 / NVFP4)."""
        self.cfg, self.state, self.blob, self.e, self.dense, self.fuse = cfg, state, Blob(), {}, dense, fuse
        # scope = (first, last, a, b): the weights of one shard of a model split by layers (layers a..b-1; the first shard also holds
        # the token tables, the last one the head and the tied embedding); None = the whole model
        self.scope = scope
        self._build()
        self.data = self.blob.build()

    # ------------------------------------------------------------ entries
    def vec(self, key, array):
        array = np.asarray(array, np.float32).reshape(-1)
        self.e[key] = {'t': 'vec', 'off': self.blob.add(array), 'n': array.size}

    def f32(self, name):
        return np.array(self.state[name], dtype=np.float32, order='C')

    def mat(self, key, name, rows, cols, small=False):
        """Matrix [rows, cols] stored under `name`; small=True forces f32."""
        s = self.state
        small = small or self.dense
        if name in s:
            array = np.asarray(s[name])
            if tuple(array.shape) != (rows, cols):
                raise ValueError(f'{name}: expected {(rows, cols)}, got {tuple(array.shape)}')
            if array.dtype == np.float16 and not small:
                fmt, data = 'f16', array
            else:
                fmt, data = 'f32', array.astype(np.float32)
            self.e[key] = {'t': 'mat', 'fmt': fmt, 'rows': rows, 'cols': cols, 'off': self.blob.add(data), 'small': small}
            return
        base = name[:-len('weight')]
        codes = np.asarray(s[base + 'q4'])
        if codes.shape != (rows, cols // 2):
            raise ValueError(f'{name}: expected NVFP4 codes {(rows, cols // 2)}, got {codes.shape}')
        amax = np.asarray(s[base + 'q4_amax'], np.float32).reshape(-1)
        if amax.size != 1:
            raise ValueError(f'{name}: per-row amax is not supported')
        if small:  # decode to f32
            from .bundle import tensor
            self.e[key] = {'t': 'mat', 'fmt': 'f32', 'rows': rows, 'cols': cols,
                           'off': self.blob.add(tensor(s, name)), 'small': True}
            return
        flat = np.stack([codes & 15, codes >> 4], -1).reshape(rows, cols // 16, 16)
        packed = (flat[..., :8] | (flat[..., 8:] << 4)).astype(np.uint8).reshape(rows, cols // 2)
        scales = np.asarray(s[base + 'q4_scales'])[:rows, :cols // 16]
        lut = scale_table(np.asarray(s[base + 'q4_fmt']).tolist(), amax[0])
        self.e[key] = {'t': 'mat', 'fmt': 'q4', 'rows': rows, 'cols': cols, 'off': self.blob.add(packed),
                       'soff': self.blob.add(scales.astype(np.uint8)), 'loff': self.blob.add(lut.astype(np.float32))}

    def bits(self, key, prefix, hidden, dim):
        b = np.asarray(self.state[f'{prefix}.bits'])           # [4, hidden, dim/8]
        if b.shape != (4, hidden, dim // 8):
            raise ValueError(f'{prefix}.bits: expected {(4, hidden, dim // 8)}, got {b.shape}')
        self.e[key] = {'t': 'bits', 'off': self.blob.add(np.transpose(b, (1, 0, 2)))}

    def residual(self, tag, prefix):
        c, n = self.cfg, self.cfg.residual
        if n.type == 'mhc':
            width = n.streams * c.dim
            self.mat(f'{tag}_w', f'{prefix}.weight', n.streams * (n.streams + 2), width, small=True)
            self.vec(f'{tag}_a', self.f32(f'{prefix}.alpha'))
            self.vec(f'{tag}_b', self.f32(f'{prefix}.bias'))
        elif n.type == 'gate':
            self.mat(f'{tag}_w', f'{prefix}.weight', c.dim, c.dim, small=True)
            self.vec(f'{tag}_b', self.f32(f'{prefix}.bias'))

    def _build(self):
        c, s = self.cfg, self.state
        D, V = c.dim, c.vocab_size
        first, last, lo, hi = self.scope or (True, True, 0, len(c.layers))
        if first or last:
            self.mat('embed', 'embedding.weight', V, c.embedding_dim)
        if first:
            self.mat('embproj', 'embedding_proj.weight', D, c.embedding_dim)
        ple = c.ple_layers
        if ple and first:
            n, p = len(ple), c.ple_dim
            self.mat('ple_table', 'ple.token_table.weight', V, n * p)
            if self.e['ple_table']['fmt'] == 'q4':
                raise ValueError('the PLE table cannot be NVFP4')
            self.mat('ple_proj', 'ple.embedding_proj.weight', n * p, D)
            self.vec('ple_norm', self.f32('ple.projection_norm.weight'))
        for i, layer in enumerate(c.layers):
            if not lo <= i < hi:
                continue
            b, f = f'block{i + 1}', f'l{i}'
            if layer.type == 'block':
                a = layer.attn
                self.vec(f'{f}_an', self.f32(f'{b}.attn_norm.weight'))
                self.mat(f'{f}_wq', f'{b}.attn.q_proj.weight', a.heads * a.head_dim, D)
                if a.kv_from is None:
                    self.mat(f'{f}_wk', f'{b}.attn.k_proj.weight', a.kv_heads * a.head_dim, D)
                    self.mat(f'{f}_wv', f'{b}.attn.v_proj.weight', a.kv_heads * a.head_dim, D)
                self.mat(f'{f}_wo', f'{b}.attn.o_proj.weight', D, a.heads * a.head_dim)
                if len(a.windows) > 1:
                    self.mat(f'{f}_gw', f'{b}.attn.window_gate.weight', a.heads * len(a.windows), D, small=True)
                    self.vec(f'{f}_gb', self.f32(f'{b}.attn.window_gate.bias'))
                self.vec(f'{f}_fn', self.f32(f'{b}.ffn_norm.weight'))
                self.residual(f'{f}_ra', f'{b}.attn_residual')
                self.residual(f'{f}_rf', f'{b}.ffn_residual')
            else:
                self.vec(f'{f}_fn', self.f32(f'{b}.norm.weight'))
                self.residual(f'{f}_rf', f'{b}.residual')
            ffn, h = layer.ffn, layer.ffn.hidden
            if ffn.kind == 'moe':
                self.mat(f'{f}_router', f'{b}.ffn.router.weight', ffn.experts, D, small=True)
                self.vec(f'{f}_rbias', self.f32(f'{b}.ffn.selection_bias'))
                names = [f'{b}.ffn.experts.{e}' for e in range(ffn.experts)]
                if ffn.shared:
                    names.append(f'{b}.ffn.shared_expert')
            else:
                names = [f'{b}.ffn']
            for e, prefix in enumerate(names):
                self.mat(f'{f}_x{e}w', f'{prefix}.weight', h, D)
                self.mat(f'{f}_x{e}d', f'{prefix}.down_proj.weight', D, h)
                self.bits(f'{f}_x{e}b', prefix, h, D)
                if self.fuse:   # [W; W*M0; ..; W*M3]: one matrix-vector product yields the full and the four gates
                    w = tensor(s, f'{prefix}.weight')
                    masks = np.unpackbits(np.asarray(s[f'{prefix}.bits']), axis=-1, bitorder='little')
                    fused = np.concatenate([w] + [w * masks[m] for m in range(4)], 0).astype(np.float32)
                    self.e[f'{f}_x{e}f'] = {'t': 'mat', 'fmt': 'f32', 'rows': 5 * h, 'cols': D, 'off': self.blob.add(fused)}
            fmts = {(self.e[f'{f}_x{e}w']['fmt'], self.e[f'{f}_x{e}d']['fmt']) for e in range(len(names))}
            if len(fmts) != 1:
                raise ValueError(f'layer {i}: experts of one layer must share their weight formats, got {fmts}')
            if i in ple:
                p = c.ple_dim
                self.mat(f'{f}_pg', f'{b}.ple_read.gate.weight', p, D)
                self.mat(f'{f}_po', f'{b}.ple_read.out_proj.weight', D, p)
                self.vec(f'{f}_pn', self.f32(f'{b}.ple_read.output_norm.weight'))
        if not last:
            self._tables(lo, hi)
            return
        if c.residual.type == 'mhc':
            n = c.residual.streams
            self.mat('hc_w', 'hc_head.weight', n, n * D, small=True)
            self.vec('hc_a', self.f32('hc_head.alpha'))
            self.vec('hc_b', self.f32('hc_head.bias'))
        self.vec('final_norm', self.f32('final_norm.weight'))
        self.mat('dense', 'head.dense.weight', c.embedding_dim, D, small=True)
        self.vec('dense_b', self.f32('head.dense.bias'))
        self.vec('ln_w', self.f32('head.norm.weight'))
        self.vec('ln_b', self.f32('head.norm.bias'))
        self.vec('dec_b', self.f32('head.decoder.bias'))
        self._tables(lo, hi)

    def _tables(self, lo, hi):
        c = self.cfg
        if any(layer.attn for layer in c.layers[lo:hi]) and c.max_window:
            cos, sin = cos_sin_table(c.head_dim, c.rope, c.context_len)
            self.vec('cos', cos)
            self.vec('sin', sin)
