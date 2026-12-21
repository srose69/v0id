"""C++ backend: generates one specialized translation unit per model config (sizes, formats and
layer structure as constants), compiles it with g++/clang++ -O3 -march=native and loads it.

The generated code is straight-line calls into primitives/cpp (AVX2/FMA kernels reading NVFP4 /
fp16 / fp32 weights directly, 1-bit SwiMGLU masks, SPMD thread pool with spin barriers, software
prefetch). Weights are one blob (layout.py) described by offsets baked into the source.
"""
import ctypes
import os
import shutil
import subprocess

import numpy as np

from . import ROOT
from .build import compile_cached, digest, kernel_dir, read_tree
from .layout import Layout
from .session import Session

PRIMITIVES = os.path.join(ROOT, 'primitives', 'cpp')
FMT = {'f32': 'F32', 'f16': 'F16', 'q4': 'Q4'}


def compiler():
    for name in (os.environ.get('CXX'), 'g++', 'clang++'):
        if name and shutil.which(name):
            return name
    raise RuntimeError('no C++ compiler found (need g++ or clang++)')


def cpu_signature():
    try:
        flags = next(l for l in open('/proc/cpuinfo') if l.startswith('flags'))
        return ' '.join(sorted(f for f in flags.split() if f in ('avx2', 'fma', 'f16c', 'avx512f', 'avx_vnni')))
    except OSError:
        return ''


class Gen:
    """Source emitter for one config + layout."""
    def __init__(self, cfg, layout):
        self.c, self.L, self.e = cfg, layout, layout.e
        self.mhc = cfg.residual.type == 'mhc'
        self.S = cfg.residual.streams if self.mhc else 1
        self.D = cfg.dim
        self.lines = []
        layers = cfg.layers
        self.owners = [i for i, l in enumerate(layers) if l.attn and l.attn.kv_from is None]
        self.owner_idx = {i: j for j, i in enumerate(self.owners)}
        self.ple = cfg.ple_layers
        self.ple_slot = {l: s for s, l in enumerate(self.ple)}
        self.mode = [cfg.keep_mode(i) for i in range(len(layers))]          # None | 'skip' | 'attn'
        self.every = [cfg.schedule(i)[0] for i in range(len(layers))]
        self.offset = [cfg.schedule(i)[1] for i in range(len(layers))]
        for name, value in (('dim', cfg.dim), ('embedding_dim', cfg.embedding_dim), ('ple_dim', cfg.ple_dim or 16)):
            if value % 16:
                raise ValueError(f'the C++ backend needs {name} to be a multiple of 16, got {value}')
        for layer in layers:
            if layer.attn:
                a = layer.attn
                for name, value in (('heads*head_dim', a.heads * a.head_dim), ('head_dim', a.head_dim)):
                    if value % (16 if name != 'head_dim' else 8):
                        raise ValueError(f'the C++ backend needs {name} to be a multiple of 16 (head_dim: 8)')
            if layer.ffn.hidden % 16:
                raise ValueError('the C++ backend needs ffn hidden to be a multiple of 16')

    # -------------------------------------------------------------- token schedules
    def kv_source(self, i):
        """(owner index, every, offset, slots) of the K/V cache layer i reads: positions p % every == offset
        are stored at slot (p - offset) / every."""
        a = self.c.layers[i].attn
        src = i if a.kv_from is None else a.kv_from
        return self.owner_idx[src], self.every[src], self.offset[src], self.c.context_len // self.every[src] + 1

    def trim_last_row(self):
        self.w('std::memmove(P.x, P.x + (size_t)(Tc - 1) * S * D, sizeof(float) * S * D);')
        self.w('p0 += Tc - 1; prow0 += Tc - 1; Tc = 1;')

    def sched_begin(self, i):
        """Compact the live rows whose position is selected by layer i into P.x (the full state is parked in P.xk)."""
        ev, off = self.every[i], self.offset[i]
        self.w('{')
        self.w(f'const int ev = {ev}, first = ({off} + ev - (p0 % ev)) % ev;')
        self.w('const int nk = first < Tc ? (Tc - first + ev - 1) / ev : 0;')
        self.w('if (nk > 0) {')
        self.w('for (int j = 0; j < nk; ++j) std::memcpy(P.xk + (size_t)j * S * D, P.x + (size_t)(first + j * ev) * S * D, sizeof(float) * S * D);')
        self.w('std::swap(P.x, P.xk);')
        self.w('const int Tc_full = Tc, p0_full = p0, prow_full = prow0;')
        self.w('Tc = nk; p0 += first; prow0 += first; pstep = ev;')

    def sched_end(self):
        self.w('std::swap(P.x, P.xk);')
        self.w('for (int j = 0; j < Tc; ++j) std::memcpy(P.x + (size_t)(first + j * ev) * S * D, P.xk + (size_t)j * S * D, sizeof(float) * S * D);')
        self.w('Tc = Tc_full; p0 = p0_full; prow0 = prow_full; pstep = 1;')
        self.w('}')
        self.w('}')

    # -------------------------------------------------------------- helpers
    def w(self, text=''):
        self.lines.append(text)

    def t(self, key):
        return 'Mat<%s>' % FMT[self.e[key]['fmt']]

    def fmt(self, key):
        return FMT[self.e[key]['fmt']]

    def mat_init(self, key):
        """Expression constructing the Mat<...> of a matrix entry."""
        e = self.e[key]
        if e['fmt'] == 'f32':
            return f'Mat<F32>{{reinterpret_cast<const float*>(base + {e["off"]})}}'
        if e['fmt'] == 'f16':
            return f'Mat<F16>{{reinterpret_cast<const uint16_t*>(base + {e["off"]})}}'
        return (f'Mat<Q4>{{base + {e["off"]}, base + {e["soff"]}, reinterpret_cast<const float*>(base + {e["loff"]})}}')

    def vec_init(self, key):
        return f'reinterpret_cast<const float*>(base + {self.e[key]["off"]})'

    def ffn_info(self, i):
        layer = self.c.layers[i]
        f = layer.ffn
        shared = 1 if f.kind == 'moe' and f.shared else 0
        n_experts = f.experts if f.kind == 'moe' else 0
        ne = n_experts + shared if f.kind == 'moe' else 1
        topk = f.top_k if f.kind == 'moe' else 0
        return f, n_experts, shared, ne, topk

    # -------------------------------------------------------------- weights struct
    def weights(self):
        c, e = self.c, self.e
        decl, init = [], []
        for key, v in e.items():
            if key.endswith(('_a', '_b')) and key[:-2] in self.tags and v['t'] == 'vec':
                continue
            if key.endswith('_w') and key[:-2] in self.tags:
                tag = key[:-2]
                if self.mhc:
                    decl.append(f'MhcW {tag};')
                    init.append(f'w.{tag} = MhcW{{{self.mat_init(key)}, {self.vec_init(tag + "_a")}, {self.vec_init(tag + "_b")}}};')
                else:
                    decl.append(f'Mat<F32> {tag}_w; const float* {tag}_b;')
                    init.append(f'w.{tag}_w = {self.mat_init(key)}; w.{tag}_b = {self.vec_init(tag + "_b")};')
                continue
            if self.is_expert(key):
                continue
            if v['t'] == 'vec':
                decl.append(f'const float* {key};')
                init.append(f'w.{key} = {self.vec_init(key)};')
            elif v['t'] == 'mat':
                decl.append(f'{self.t(key)} {key};')
                init.append(f'w.{key} = {self.mat_init(key)};')
        for i, layer in enumerate(c.layers):
            self.experts_weights(decl, init, i)
        return decl, init

    def experts_weights(self, decl, init, i):
        e = self.e
        f, n_exp, shared, ne, topk = self.ffn_info(i)
        fw, fd = self.fmt(f'l{i}_x0w'), self.fmt(f'l{i}_x0d')
        decl.append(f'Experts<{fw}, {fd}, {ne}> l{i}_ex;')
        for x in range(ne):
            init.append(f'w.l{i}_ex.w[{x}] = {self.mat_init(f"l{i}_x{x}w")};')
            init.append(f'w.l{i}_ex.down[{x}] = {self.mat_init(f"l{i}_x{x}d")};')
            init.append(f'w.l{i}_ex.bits[{x}] = base + {e[f"l{i}_x{x}b"]["off"]};')

    def is_expert(self, key):
        import re
        return re.fullmatch(r'l\d+_x\d+[wdb]', key) is not None

    # -------------------------------------------------------------- sublayer snippets
    def prepare(self, tag, norm):
        if self.mhc:
            self.w(f'mhc_maps<S, D, IT>(W.{tag}, P.x, Tc, EPS, P.scr, P.pre, P.post, P.res);')
            self.w('mhc_mix<S, D>(P.pre, P.x, Tc, P.li);')
            self.w(f'rmsnorm_rows<D>(P.li, W.{norm}, Tc, EPS, P.h);')
        else:
            self.w(f'rmsnorm_rows<D>(P.x, W.{norm}, Tc, EPS, P.h);')

    def merge(self, tag, row, rows, branch):
        if self.mhc:
            self.w(f'mhc_merge<S, D>(P.x + (size_t)({row}) * S * D, P.res + (size_t)({row}) * S * S, '
                   f'P.post + (size_t)({row}) * S, {branch}, {rows}, P.x2);')
        elif self.c.residual.type == 'gate':
            self.w(f'gate_merge<D>(W.{tag}_w, W.{tag}_b, P.x + (size_t)({row}) * D, {branch}, {rows}, P.scr, P.x2);')
        else:
            self.w(f'plain_merge<D>(P.x + (size_t)({row}) * D, {branch}, {rows}, P.x2);')
        self.w(f'std::memcpy(P.x, P.x2, sizeof(float) * (size_t)({rows}) * S * D);')

    def attention(self, i, layer, last_owner):
        a = layer.attn
        f = f'l{i}'
        nw = len(a.windows)
        src = i if a.kv_from is None else a.kv_from
        o = self.owner_idx[src]
        H, KVH, HD = a.heads, a.kv_heads, a.head_dim
        trim_inside = i == last_owner and self.mode[i] is None
        row0 = 'Tc - 1' if trim_inside else '0'
        o, kev, koff, caps = self.kv_source(i)
        self.w('{')
        self.w(f'const int r0 = {row0}, Tq = Tc - r0;')
        self.prepare(f'{f}_ra', f'{f}_an')
        owns = a.kv_from is None
        qb, kb = H * HD // 8, KVH * HD // 8
        self.w(f'par.pfor({qb} + {2 * kb if owns else 0}, 1, [&](int it) {{')
        self.w(f'  if (it < {qb}) gemm_rows<{self.fmt(f + "_wq")}, D>(W.{f}_wq, it * 8, it * 8 + 8, P.h + (size_t)r0 * D, D, Tq, Sh.q, {H * HD});')
        if owns:
            self.w(f'  else if (it < {qb + kb}) gemm_rows<{self.fmt(f + "_wk")}, D>(W.{f}_wk, (it - {qb}) * 8, (it - {qb}) * 8 + 8, P.h, D, Tc, Sh.k, {KVH * HD});')
            self.w(f'  else gemm_rows<{self.fmt(f + "_wv")}, D>(W.{f}_wv, (it - {qb + kb}) * 8, (it - {qb + kb}) * 8 + 8, P.h, D, Tc, Sh.v, {KVH * HD});')
        self.w('});')
        if owns:
            self.w(f'par.pfor(Tc * {KVH}, 1, [&](int it) {{')
            self.w(f'  const int t = it / {KVH}, g = it % {KVH};')
            self.w(f'  float kv[{HD}];')
            self.w(f'  std::memcpy(kv, Sh.k + (size_t)t * {KVH * HD} + g * {HD}, sizeof(kv));')
            self.w(f'  const int pos = p0 + t * pstep, slot = (pos - {koff}) / {kev};')
            self.w(f'  rope_pairs<{HD}>(kv, c.cos + (size_t)pos * {HD // 2}, c.sin + (size_t)pos * {HD // 2});')
            self.w(f'  std::memcpy(c.kc[{o}] + ((size_t)g * {caps} + slot) * {HD}, kv, sizeof(kv));')
            self.w(f'  std::memcpy(c.vc[{o}] + ((size_t)g * {caps} + slot) * {HD}, Sh.v + (size_t)t * {KVH * HD} + g * {HD}, sizeof(kv));')
            self.w('});')
            if i == last_owner:
                self.w('if (!job.want) return;')
        self.w(f'static constexpr int kWin[{nw}] = {{{", ".join(map(str, a.windows))}}};')
        self.w(f'par.pfor(Tq * {H}, 1, [&](int it) {{')
        self.w(f'  const int tq = it / {H}, hh = it % {H}, t = r0 + tq, qpos = p0 + t * pstep, g = hh / {H // KVH};')
        self.w(f'  float qv[{HD}], ow[{nw}][{HD}];')
        self.w(f'  std::memcpy(qv, Sh.q + (size_t)tq * {H * HD} + hh * {HD}, sizeof(qv));')
        self.w(f'  rope_pairs<{HD}>(qv, c.cos + (size_t)qpos * {HD // 2}, c.sin + (size_t)qpos * {HD // 2});')
        self.w(f'  for (int d = 0; d < {HD}; ++d) qv[d] *= {1.0 / (HD ** 0.5)!r}f;')
        self.w(f'  const float* kc = c.kc[{o}] + (size_t)g * {caps} * {HD};')
        self.w(f'  const float* vc = c.vc[{o}] + (size_t)g * {caps} * {HD};')
        self.w(f'  const int ke = qpos >= {koff} ? (qpos - {koff}) / {kev} + 1 : 0;   // cached slots at or before this position')
        self.w(f'  for (int wi = 0; wi < {nw}; ++wi) {{')
        self.w(f'    const int low = qpos + 1 > kWin[wi] ? qpos + 1 - kWin[wi] : 0, ks = low <= {koff} ? 0 : (low - {koff} + {kev} - 1) / {kev};')
        self.w(f'    attend<{HD}>(qv, kc, vc, ks, std::max(ks, ke), P.scores, ow[wi]);')
        self.w('  }')
        if nw == 1:
            self.w(f'  std::memcpy(Sh.att + (size_t)tq * {H * HD} + hh * {HD}, ow[0], sizeof(qv));')
        else:
            self.w(f'  float gl[{nw}], top = -1e30f, sum = 0.f;')
            self.w(f'  gemm_rows<F32, D>(W.{f}_gw, hh * {nw}, hh * {nw} + {nw}, P.h + (size_t)t * D, D, 1, gl, {nw}, W.{f}_gb, hh * {nw});')
            self.w(f'  for (int wi = 0; wi < {nw}; ++wi) top = std::max(top, gl[wi]);')
            self.w(f'  for (int wi = 0; wi < {nw}; ++wi) {{ gl[wi] = std::exp(gl[wi] - top); sum += gl[wi]; }}')
            self.w(f'  float* dst = Sh.att + (size_t)tq * {H * HD} + hh * {HD};')
            self.w(f'  for (int d = 0; d < {HD}; ++d) {{ float acc = 0.f; for (int wi = 0; wi < {nw}; ++wi) acc += gl[wi] / sum * ow[wi][d]; dst[d] = acc; }}')
        self.w('});')
        self.w(f'pgemm<{self.fmt(f + "_wo")}, {H * HD}>(par, W.{f}_wo, D, Sh.att, {H * HD}, Tq, Sh.o, D);')
        self.merge(f'{f}_ra', 'r0', 'Tq', 'Sh.o')
        if trim_inside:
            self.w('p0 += r0; prow0 += r0; Tc = Tq;')
        self.w('}')

    def ffn(self, i, layer):
        f = f'l{i}'
        fcfg, n_exp, shared, ne, topk = self.ffn_info(i)
        h = fcfg.hidden
        fw, fd = self.fmt(f'{f}_x0w'), self.fmt(f'{f}_x0d')
        self.w('{')
        self.prepare(f'{f}_rf', f'{f}_fn')
        router = f'&W.{f}_router' if n_exp else 'nullptr'
        bias = f'W.{f}_rbias' if n_exp else 'nullptr'
        self.w(f'ffn_route<D, {n_exp}, {topk}, {shared}, {ne}>({router}, {bias}, P.h, Tc, P.scr, P.lists{i});')
        self.w(f'ffn_experts<{fw}, {fd}, D, {h}, {ne}, {topk}>(par, W.{f}_ex, P.lists{i}, P.h, Tc, Sh.hidden, Sh.o);')
        self.merge(f'{f}_rf', '0', 'Tc', 'Sh.o')
        self.w('}')

    def ple_read(self, i):
        if i not in self.ple_slot:
            return
        f, slot = f'l{i}', self.ple_slot[i]
        self.w('{')
        self.w(f'pgemm<{self.fmt(f + "_pg")}, D>(par, W.{f}_pg, PD, P.x, D, Tc * S, Sh.pg, PD);')
        self.w('for (int r = 0; r < Tc * S; ++r) {')
        self.w(f'  const float* pl = P.ple_in + ((size_t)(prow0 + (r / S) * pstep) * NPL + {slot}) * PD;')
        self.w('  for (int j = 0; j < PD; j += 8)')
        self.w('    _mm256_storeu_ps(P.g2 + (size_t)r * PD + j, _mm256_mul_ps(gelu256(_mm256_loadu_ps(Sh.pg + (size_t)r * PD + j)), _mm256_loadu_ps(pl + j)));')
        self.w('}')
        self.w(f'pgemm<{self.fmt(f + "_po")}, PD>(par, W.{f}_po, D, P.g2, PD, Tc * S, Sh.po, D);')
        self.w(f'rmsnorm_rows<D>(Sh.po, W.{f}_pn, Tc * S, EPS, P.x2);')
        self.w('for (size_t i = 0; i < (size_t)Tc * S * D; i += 8) _mm256_storeu_ps(P.x + i, _mm256_add_ps(_mm256_loadu_ps(P.x + i), _mm256_loadu_ps(P.x2 + i)));')
        self.w('}')

    def loop_open(self, n):
        self.w(f'for (int loop = 0; loop < {n}; ++loop) {{')

    def loop_close(self):
        self.w('}')

    def emit_layer(self, i, layer, last_owner):
        w, mode = self.w, self.mode[i]
        if layer.type == 'block':
            if mode == 'attn':
                self.sched_begin(i)
                self.attention(i, layer, last_owner)
                self.sched_end()
                if i == last_owner:
                    self.trim_last_row()      # no later layer owns K/V: only the last token continues
                self.ffn(i, layer)
                self.ple_read(i)
                return
            if mode == 'skip':
                self.sched_begin(i)
            self.attention(i, layer, last_owner)
            self.ffn(i, layer)
            self.ple_read(i)
        else:
            if mode == 'skip':
                self.sched_begin(i)
            self.loop_open(layer.loops)
            self.ffn(i, layer)
            self.ple_read(i)
            self.loop_close()
        if mode == 'skip':
            self.sched_end()
            if i == last_owner:
                self.trim_last_row()

    # -------------------------------------------------------------- whole translation unit
    def generate(self):
        c, e = self.c, self.e
        layers = c.layers
        self.tags = {k[:-2] for k in e if k.endswith('_w') and (k[:-2].endswith(('_ra', '_rf')))}
        head_dim = c.head_dim if any(l.attn for l in layers) else 8
        n_ple, pd = len(self.ple), c.ple_dim or 16
        sd = self.S * self.D
        n_mhc = self.S * (self.S + 2)
        scr = max(sd + n_mhc if self.mhc else self.D, self.D, max((self.ffn_info(i)[1] for i in range(len(layers))), default=1))
        hq = max((l.attn.heads * l.attn.head_dim for l in layers if l.attn), default=8)
        hkv = max((l.attn.kv_heads * l.attn.head_dim for l in layers if l.attn), default=8)
        ne_max = max(self.ffn_info(i)[3] for i in range(len(layers)))
        h_max = max(l.ffn.hidden for l in layers)
        max_win = min(c.context_len, max(c.max_window, 16))
        decl, init = self.weights()
        last_owner = self.owners[-1] if self.owners else -1

        w = self.w
        w('// Generated by dynamik/cpp.py. Do not edit; delete to rebuild.')
        w('#include "v0id.hpp"')
        w('using namespace v0;')
        w('namespace {')
        w(f'constexpr int V = {c.vocab_size}, D = {self.D}, S = {self.S}, EDIM = {c.embedding_dim}, CAP = {c.context_len};')
        w(f'constexpr int IT = {getattr(c.residual, "sinkhorn_iters", 1)}, NPL = {max(n_ple, 1)}, PD = {pd}, NO = {max(len(self.owners), 1)};')
        w(f'constexpr float EPS = {c.norm_eps!r}f;')
        w('struct Weights {')
        for d in decl:
            w('  ' + d)
        w('};')
        w('void init_weights(Weights& w, const uint8_t* base) {')
        for s in init:
            w('  ' + s)
        w('}')
        w('struct Shared {')
        w(f'  float *q, *k, *v, *att, *o, *hidden, *pg, *po, *pproj;')
        w('};')
        w('struct Priv {')
        w('  float *x, *xk, *x2, *li, *h, *pre, *post, *res, *scr, *emb, *orig, *ple_in, *g2, *row, *scores, *y;')
        for i in range(len(layers)):
            _, _, _, ne, topk = self.ffn_info(i)
            w(f'  FfnLists<{ne}, {topk}> lists{i};')
        w('};')
        w('struct Ctx {')
        w('  Pool pool; Weights w; Shared sh; std::vector<Priv*> priv;')
        w(f'  float *kc[NO], *vc[NO]; const float *cos, *sin;')
        w('  explicit Ctx(int n) : pool(n) {}')
        w('};')
        w('struct Job { Ctx* c; const int32_t* ids; int T, pos0, want; float* logits; };')
        w('')
        w('void forward_thread(const Job& job, int tid) {')
        w('  Ctx& c = *job.c;')
        w('  Par par{&c.pool, tid};')
        w('  Priv& P = *c.priv[tid];')
        w('  Shared& Sh = c.sh;')
        w('  const Weights& W = c.w;')
        w('  const int T = job.T;')
        w('  int Tc = T, p0 = job.pos0, prow0 = 0, pstep = 1;   // live rows, position of the first live row, its row in ple_in, row stride')
        w('  (void)p0; (void)prow0; (void)pstep;')
        w(f'  for (int t = 0; t < T; ++t) gather_row(W.embed, job.ids[t], P.emb + (size_t)t * EDIM, EDIM);')
        w(f'  gemm_rows<{self.fmt("embproj")}, EDIM>(W.embproj, 0, D, P.emb, EDIM, T, P.orig, D);')
        w('  for (int t = 0; t < T; ++t) for (int s = 0; s < S; ++s) std::memcpy(P.x + ((size_t)t * S + s) * D, P.orig + (size_t)t * D, sizeof(float) * D);')
        if self.ple:
            w(f'  pgemm<{self.fmt("ple_proj")}, D>(par, W.ple_proj, NPL * PD, P.orig, D, T, Sh.pproj, NPL * PD);')
            w('  for (int t = 0; t < T; ++t) {')
            w('    gather_row(W.ple_table, job.ids[t], P.row, NPL * PD);')
            w('    for (int l = 0; l < NPL; ++l) {')
            w('      const float* pr = Sh.pproj + ((size_t)t * NPL + l) * PD;')
            w('      float ss = 0.f;')
            w(f'      for (int j = 0; j < PD; ++j) {{ float v = pr[j] * {c.dim ** -.5!r}f; ss += v * v; }}')
            w('      float r = 1.f / std::sqrt(ss / PD + EPS);')
            w('      for (int j = 0; j < PD; ++j)')
            w(f'        P.ple_in[((size_t)t * NPL + l) * PD + j] = (pr[j] * {c.dim ** -.5!r}f * r * W.ple_norm[j] + P.row[l * PD + j] * {pd ** .5!r}f) * {2. ** -.5!r}f;')
            w('    }')
            w('  }')
        if not self.owners:
            w('  if (!job.want) return;')
            w('  std::memmove(P.x, P.x + (size_t)(Tc - 1) * S * D, sizeof(float) * S * D);')
            w('  p0 += Tc - 1; prow0 += Tc - 1; Tc = 1;')
        for i, layer in enumerate(layers):
            w(f'  // ---- layer {i}: {layer.type}')
            self.emit_layer(i, layer, last_owner)
        w('  // ---- head')
        if self.mhc:
            w('  {')
            w('    float ss = 0.f;')
            w('    for (int j = 0; j < S * D; ++j) ss += P.x[j] * P.x[j];')
            w('    float r = 1.f / std::sqrt(ss / (S * D) + EPS), lg[S];')
            w('    for (int j = 0; j < S * D; ++j) P.x2[j] = P.x[j] * r;')
            w('    gemm_rows<F32, S * D>(W.hc_w, 0, S, P.x2, S * D, 1, lg, S);')
            w('    for (int j = 0; j < D; ++j) P.li[j] = 0.f;')
            w('    for (int s = 0; s < S; ++s) {')
            w('      float g = sigmoid1(W.hc_a[0] * lg[s] + W.hc_b[s]);')
            w('      for (int j = 0; j < D; ++j) P.li[j] += g * P.x[s * D + j];')
            w('    }')
            w('  }')
            w('  rmsnorm_rows<D>(P.li, W.final_norm, 1, EPS, P.h);')
        else:
            w('  rmsnorm_rows<D>(P.x, W.final_norm, 1, EPS, P.h);')
        w('  {')
        w('    float* y = P.y;')
        w('    gemm_rows<F32, D>(W.dense, 0, EDIM, P.h, D, 1, y, EDIM, W.dense_b);')
        w('    float mean = 0.f, var = 0.f;')
        w('    for (int j = 0; j < EDIM; ++j) { y[j] = gelu1(y[j]); mean += y[j]; }')
        w('    mean /= EDIM;')
        w('    for (int j = 0; j < EDIM; ++j) var += (y[j] - mean) * (y[j] - mean);')
        w('    float inv = 1.f / std::sqrt(var / EDIM + EPS);')
        w('    for (int j = 0; j < EDIM; ++j) y[j] = (y[j] - mean) * inv * W.ln_w[j] + W.ln_b[j];')
        w('  }')
        w(f'  pgemm<{self.fmt("embed")}, EDIM>(par, W.embed, V, P.y, EDIM, 1, job.logits, V, W.dec_b, 32);')
        w('}')
        w('}  // namespace')
        w('')
        w('extern "C" {')
        w('void* v0id_create(const uint8_t* base, int threads) {')
        w('  Ctx* c = new Ctx(threads);')
        w('  init_weights(c->w, base);')
        if c.max_window:
            w(f'  c->cos = reinterpret_cast<const float*>(base + {e["cos"]["off"]});')
            w(f'  c->sin = reinterpret_cast<const float*>(base + {e["sin"]["off"]});')
        for j, i in enumerate(self.owners):
            a = layers[i].attn
            slots = self.c.context_len // self.every[i] + 1
            w(f'  c->kc[{j}] = alloc_array<float>((size_t){a.kv_heads} * {slots} * {a.head_dim});')
            w(f'  c->vc[{j}] = alloc_array<float>((size_t){a.kv_heads} * {slots} * {a.head_dim});')
        sh = 'c->sh'
        w(f'  {sh}.q = alloc_array<float>((size_t)kMaxT * {hq}); {sh}.att = alloc_array<float>((size_t)kMaxT * {hq});')
        w(f'  {sh}.k = alloc_array<float>((size_t)kMaxT * {hkv}); {sh}.v = alloc_array<float>((size_t)kMaxT * {hkv});')
        w(f'  {sh}.o = alloc_array<float>((size_t)kMaxT * D);')
        w(f'  {sh}.hidden = alloc_array<float>((size_t){ne_max} * kMaxT * {h_max});')
        w(f'  {sh}.pg = alloc_array<float>((size_t)kMaxT * S * PD); {sh}.po = alloc_array<float>((size_t)kMaxT * S * D);')
        w(f'  {sh}.pproj = alloc_array<float>((size_t)kMaxT * NPL * PD);')
        w('  for (int t = 0; t < threads; ++t) {')
        w('    Priv* p = new Priv();')
        for name, size in (('x', 'kMaxT * S * D'), ('xk', 'kMaxT * S * D'), ('x2', 'kMaxT * S * D'), ('li', 'kMaxT * D'), ('h', 'kMaxT * D'),
                           ('pre', 'kMaxT * S'), ('post', 'kMaxT * S'), ('res', 'kMaxT * S * S'),
                           ('scr', f'kMaxT * {scr}'), ('emb', 'kMaxT * EDIM'), ('orig', 'kMaxT * D'),
                           ('ple_in', 'kMaxT * NPL * PD'), ('g2', 'kMaxT * S * PD'), ('row', 'NPL * PD'),
                           ('scores', f'{max_win} + 32'), ('y', 'EDIM')):
            w(f'    p->{name} = alloc_array<float>((size_t)({size}));')
        w('    c->priv.push_back(p);')
        w('  }')
        w('  return c;')
        w('}')
        w('int v0id_forward(void* ctx, const int32_t* ids, int T, int pos0, int want, float* logits) {')
        w('  Ctx* c = static_cast<Ctx*>(ctx);')
        w('  if (T < 1 || T > (int)kMaxT || pos0 < 0 || pos0 + T > CAP) return 1;   // out of range: nothing is touched')
        w('  Job job{c, ids, T, pos0, want, logits};')
        w('  c->pool.run([](void* a, int tid) { forward_thread(*static_cast<Job*>(a), tid); }, &job);')
        w('  return 0;')
        w('}')
        w('void v0id_destroy(void* ctx) { delete static_cast<Ctx*>(ctx); }')
        w('}')
        return '\n'.join(self.lines) + '\n'


class CppSession(Session):
    abi = 'cpu'

    def __init__(self, cfg, layout, lib_path, threads):
        super().__init__()
        self.lib_path = lib_path
        self.capacity = cfg.context_len
        self.chunk = 128
        self.layout, self.vocab = layout, cfg.vocab_size
        self.lib = ctypes.CDLL(lib_path)
        self.lib.v0id_create.restype = ctypes.c_void_p
        self.lib.v0id_create.argtypes = [ctypes.c_void_p, ctypes.c_int]
        self.lib.v0id_forward.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        self.lib.v0id_forward.restype = ctypes.c_int
        self.lib.v0id_destroy.argtypes = [ctypes.c_void_p]
        self.blob = layout.data
        self.ctx = self.lib.v0id_create(self.blob.ctypes.data, threads)
        self.logits = np.zeros(self.vocab, np.float32)
        self.threads = threads

    def _forward(self, ids, pos0, want_logits):
        ids = np.ascontiguousarray(ids, np.int32)
        if self.lib.v0id_forward(self.ctx, ids.ctypes.data, len(ids), pos0, int(want_logits), self.logits.ctypes.data):
            raise ValueError('v0id_forward: token count or positions out of range')
        return self.logits.copy() if want_logits else np.empty(0, np.float32)

    def __del__(self):
        try:
            self.lib.v0id_destroy(self.ctx)
        except Exception:
            pass


def build(cfg, state, bundle_path, threads=None, rebuild=False, **_):
    layout = Layout(cfg, state)
    source = Gen(cfg, layout).generate()
    cxx = compiler()
    flags = ['-O3', '-march=native', '-std=c++20', '-fPIC', '-shared', '-pthread', '-fno-math-errno', '-fno-trapping-math',
             '-Wno-unused-result', f'-I{PRIMITIVES}']
    key = digest(source, read_tree(PRIMITIVES, ('.hpp',)), cxx, ' '.join(flags), cpu_signature())
    lib = compile_cached(kernel_dir(bundle_path), f'cpp_{key}', source, 'cpp',
                         lambda src, out: [cxx, *flags, src, '-o', out], rebuild)
    return CppSession(cfg, layout, lib, threads or min(os.cpu_count() or 1, 8))
