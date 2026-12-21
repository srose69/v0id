"""CUDA backend: generates one .cu per model config (host code launching kernels from
primitives/cuda/kernels.cuh with the config's sizes as template arguments), compiles it with
nvcc for the device's architecture and loads it. Weights are uploaded once as a single blob and
read in their stored format (f32 / f16 / NVFP4) by the kernels.
"""
import ctypes
import os
import re
import shutil
import subprocess

import numpy as np

from . import ROOT
from .build import compile_cached, digest, kernel_dir, read_tree
from .cpp import FMT, Gen
from .layout import Layout
from .session import Session

PRIMITIVES = os.path.join(ROOT, 'primitives', 'cuda')


def nvcc():
    for candidate in (os.environ.get('NVCC'), shutil.which('nvcc'), '/usr/local/cuda/bin/nvcc'):
        if candidate and os.path.exists(candidate):
            return candidate
    raise RuntimeError('nvcc not found (set NVCC or add CUDA to PATH)')


def host_compiler():
    """nvcc 12.0 accepts gcc <= 12: prefer an installed g++-12 / g++-11 / g++-10 over a newer default g++."""
    for name in (os.environ.get('NVCC_CCBIN'), 'g++-12', 'g++-11', 'g++-10', 'g++'):
        if name and shutil.which(name):
            return shutil.which(name)
    raise RuntimeError('no host C++ compiler for nvcc')


def device_arch(device):
    """sm_XY of CUDA device `device` (as numbered by CUDA_VISIBLE_DEVICES), via nvidia-smi."""
    visible = os.environ.get('CUDA_VISIBLE_DEVICES')
    physical = visible.split(',')[device] if visible else str(device)
    out = subprocess.run(['nvidia-smi', '-i', physical, '--query-gpu=compute_cap', '--format=csv,noheader'],
                         capture_output=True, text=True)
    if out.returncode:
        raise RuntimeError(f'cannot query device {device}: {out.stderr.strip()}')
    return 'sm_' + out.stdout.strip().replace('.', '')


class CudaGen(Gen):
    def __init__(self, cfg, layout):
        super().__init__(cfg, layout)
        for i, layer in enumerate(cfg.layers):
            if layer.attn:
                if len(layer.attn.windows) > 8:
                    raise ValueError('the CUDA backend supports up to 8 windows per layer')
                if min(max(layer.attn.windows), cfg.context_len) > 12000:
                    raise ValueError('the CUDA backend keeps attention scores in shared memory (<= 12000 keys)')
            f = layer.ffn
            if f.kind == 'moe' and f.experts > 32:
                raise ValueError('the CUDA backend supports up to 32 routed experts')

    def mat_init(self, key):
        e = self.e[key]
        if e['fmt'] == 'f32':
            return f'Mat<F32>{{reinterpret_cast<const float*>(base + {e["off"]})}}'
        if e['fmt'] == 'f16':
            return f'Mat<F16>{{reinterpret_cast<const __half*>(base + {e["off"]})}}'
        return f'Mat<Q4>{{base + {e["off"]}, base + {e["soff"]}, reinterpret_cast<const float*>(base + {e["loff"]})}}'

    def experts_weights(self, decl, init, i):
        e = self.e
        f, n_exp, shared, ne, topk = self.ffn_info(i)
        fw, fd = self.fmt(f'l{i}_x0w'), self.fmt(f'l{i}_x0d')
        decl.append(f'const Mat<{fw}>* l{i}_ws; const Mat<{fd}>* l{i}_ds; const uint8_t* const* l{i}_bits;')
        init.append('{')
        init.append(f'  Mat<{fw}> hw[{ne}]; Mat<{fd}> hd[{ne}]; const uint8_t* hb[{ne}];')
        for x in range(ne):
            init.append(f'  hw[{x}] = {self.mat_init(f"l{i}_x{x}w")}; hd[{x}] = {self.mat_init(f"l{i}_x{x}d")};')
            init.append(f'  hb[{x}] = base + {e[f"l{i}_x{x}b"]["off"]};')
        init.append(f'  w.l{i}_ws = to_device(hw, sizeof(hw)); w.l{i}_ds = to_device(hd, sizeof(hd));')
        init.append(f'  w.l{i}_bits = reinterpret_cast<const uint8_t* const*>(to_device(hb, sizeof(hb)));')
        init.append('}')

    # ---------------------------------------------------------------- token schedules, loops (host side)
    def trim_last_row(self):
        self.w('copy(st, c.x, c.x + (size_t)(Tc - 1) * S * D, (size_t)S * D);')
        self.w('p0 += Tc - 1; prow0 += Tc - 1; Tc = 1;')

    def sched_begin(self, i):
        self.w('{')
        self.w(f'const int ev = {self.every[i]}, first = ({self.offset[i]} + ev - (p0 % ev)) % ev;')
        self.w('const int nk = first < Tc ? (Tc - first + ev - 1) / ev : 0;')
        self.w('if (nk > 0) {')
        self.w('gather_rows_k<<<nk, 128, 0, st>>>(c.xk, c.x, first, ev, (size_t)S * D);')
        self.w('std::swap(c.x, c.xk);')
        self.w('const int Tc_full = Tc, p0_full = p0, prow_full = prow0;')
        self.w('Tc = nk; p0 += first; prow0 += first; pstep = ev;')

    def sched_end(self):
        self.w('std::swap(c.x, c.xk);')
        self.w('scatter_rows_k<<<Tc, 128, 0, st>>>(c.x, c.xk, first, ev, (size_t)S * D);')
        self.w('Tc = Tc_full; p0 = p0_full; prow0 = prow_full; pstep = 1;')
        self.w('}')
        self.w('}')

    # ---------------------------------------------------------------- host code per sublayer
    def prepare(self, tag, norm):
        if self.mhc:
            self.w(f'mhc_maps_k<S, D, IT><<<Tc, 256, 0, st>>>(W.{tag}.w, W.{tag}.alpha, W.{tag}.bias, c.x, EPS, c.pre, c.post, c.res);')
            self.w('mhc_mix_k<S, D><<<Tc, 128, 0, st>>>(c.pre, c.x, c.li);')
            self.w(f'rmsnorm<D>(st, c.li, W.{norm}, Tc, EPS, c.h);')
        else:
            self.w(f'rmsnorm<D>(st, c.x, W.{norm}, Tc, EPS, c.h);')

    def merge(self, tag, row, rows, branch):
        if self.mhc:
            self.w(f'mhc_merge_k<S, D><<<{rows}, 128, 0, st>>>(c.x + (size_t)({row}) * S * D, c.res + (size_t)({row}) * S * S, '
                   f'c.post + (size_t)({row}) * S, {branch}, c.x2);')
            self.w(f'copy(st, c.x, c.x2, (size_t)({rows}) * S * D);')
        else:
            if row != '0':   # in-place merges: first move the live rows to the start of the state
                self.w(f'copy(st, c.x2, c.x + (size_t)({row}) * D, (size_t)({rows}) * D);')
                self.w(f'copy(st, c.x, c.x2, (size_t)({rows}) * D);')
            if self.c.residual.type == 'gate':
                self.w(f'gemm<F32, D>(st, W.{tag}_w, D, c.x, D, {rows}, c.scr, D, W.{tag}_b);')
                self.w(f'gate_apply_k<<<((size_t)({rows}) * D + 255) / 256, 256, 0, st>>>(c.x, c.scr, {branch}, c.x, (size_t)({rows}) * D);')
            else:
                self.w(f'add(st, c.x, {branch}, (size_t)({rows}) * D);')

    def attention(self, i, layer, last_owner):
        a = layer.attn
        f = f'l{i}'
        nw = len(a.windows)
        H, KVH, HD = a.heads, a.kv_heads, a.head_dim
        owns = a.kv_from is None
        trim_inside = i == last_owner and self.mode[i] is None
        row0 = 'Tc - 1' if trim_inside else '0'
        o, kev, koff, caps = self.kv_source(i)
        maxwin = min(max(a.windows), self.c.context_len)
        self.w('{')
        self.w(f'const int r0 = {row0}, Tq = Tc - r0;')
        self.prepare(f'{f}_ra', f'{f}_an')
        self.w(f'gemm<{self.fmt(f + "_wq")}, D>(st, W.{f}_wq, {H * HD}, c.h + (size_t)r0 * D, D, Tq, c.q, {H * HD});')
        if owns:
            self.w(f'gemm<{self.fmt(f + "_wk")}, D>(st, W.{f}_wk, {KVH * HD}, c.h, D, Tc, c.k, {KVH * HD});')
            self.w(f'gemm<{self.fmt(f + "_wv")}, D>(st, W.{f}_wv, {KVH * HD}, c.h, D, Tc, c.v, {KVH * HD});')
            self.w(f'rope_kv_k<{HD}><<<Tc * {KVH}, 64, 0, st>>>(c.k, c.v, {KVH}, c.kc[{o}], c.vc[{o}], c.cos, c.sin, p0, pstep, {kev}, {koff}, {caps});')
            if i == last_owner:
                self.w('if (!want) { CUDA_CHECK(cudaStreamSynchronize(st)); return; }')
        gate = f'W.{f}_gw, W.{f}_gb' if nw > 1 else 'Mat<F32>{nullptr}, nullptr'
        self.w(f'attn_k<{HD}, {H}, {KVH}, D, {nw}><<<Tq * {H}, 256, {maxwin} * sizeof(float), st>>>(c.q, c.kc[{o}], c.vc[{o}], '
               f'c.cos, c.sin, c.win{i}, {gate}, c.h, r0, p0, pstep, {kev}, {koff}, {caps}, c.att);')
        self.w(f'gemm<{self.fmt(f + "_wo")}, {H * HD}>(st, W.{f}_wo, D, c.att, {H * HD}, Tq, c.o, D);')
        self.merge(f'{f}_ra', 'r0', 'Tq', 'c.o')
        if trim_inside:
            self.w('p0 += r0; prow0 += r0; Tc = Tq;')
        self.w('}')

    def ffn(self, i, layer):
        f = f'l{i}'
        fcfg, n_exp, shared, ne, topk = self.ffn_info(i)
        h = fcfg.hidden
        ns = topk + shared if n_exp else 1          # expert slots per token
        fw, fd = self.fmt(f'{f}_x0w'), self.fmt(f'{f}_x0d')
        self.w('{')
        self.prepare(f'{f}_rf', f'{f}_fn')
        if n_exp:
            self.w(f'route_k<D, {n_exp}, {topk}, {shared}, {ns}><<<Tc, {n_exp * 32}, 0, st>>>(W.{f}_router, W.{f}_rbias, c.h, c.sel, c.wgt);')
        else:
            self.w('fill_dense_k<<<(Tc + 127) / 128, 128, 0, st>>>(c.sel, c.wgt, Tc);')
        self.w(f'swimglu_k<{fw}, D, {h}, {ns}><<<dim3({h // 4}, Tc * {ns}), 128, 0, st>>>(W.{f}_ws, W.{f}_bits, c.sel, c.h, c.hidden);')
        self.w(f'down_k<{fd}, {h}, D, {ns}><<<dim3((D + 3) / 4, Tc), 128, 0, st>>>(W.{f}_ds, c.sel, c.wgt, c.hidden, c.o);')
        self.merge(f'{f}_rf', '0', 'Tc', 'c.o')
        self.w('}')

    def ple_read(self, i):
        if i not in self.ple_slot:
            return
        f, slot = f'l{i}', self.ple_slot[i]
        self.w('{')
        self.w(f'gemm<{self.fmt(f + "_pg")}, D>(st, W.{f}_pg, PD, c.x, D, Tc * S, c.pg, PD);')
        self.w(f'gelu_mul_k<PD><<<Tc * S, 128, 0, st>>>(c.pg, c.ple_in, S, NPL, {slot}, prow0, pstep, c.g2);')
        self.w(f'gemm<{self.fmt(f + "_po")}, PD>(st, W.{f}_po, D, c.g2, PD, Tc * S, c.po, D);')
        self.w(f'rmsnorm<D>(st, c.po, W.{f}_pn, Tc * S, EPS, c.x2);')
        self.w('add(st, c.x, c.x2, (size_t)Tc * S * D);')
        self.w('}')

    # ---------------------------------------------------------------- translation unit
    def generate(self):
        c, e = self.c, self.e
        layers = c.layers
        self.tags = {k[:-2] for k in e if k.endswith('_w') and (k[:-2].endswith(('_ra', '_rf')))}
        n_ple, pd = len(self.ple), c.ple_dim or 16
        last_owner = self.owners[-1] if self.owners else -1
        sd = self.S * self.D
        hq = max((l.attn.heads * l.attn.head_dim for l in layers if l.attn), default=8)
        hkv = max((l.attn.kv_heads * l.attn.head_dim for l in layers if l.attn), default=8)
        ne_max = max((self.ffn_info(i)[4] + self.ffn_info(i)[2]) if self.ffn_info(i)[1] else 1 for i in range(len(layers)))  # slots per token
        h_max = max(l.ffn.hidden for l in layers)
        decl, init = self.weights()
        w = self.w
        w('// Generated by dynamik/cuda.py. Do not edit; delete to rebuild.')
        w('#include "kernels.cuh"')
        w('using namespace v0;')
        w('#define CUDA_CHECK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "CUDA error %s at %s:%d\\n", cudaGetErrorString(e_), __FILE__, __LINE__); abort(); } } while (0)')
        w('namespace {')
        w(f'constexpr int V = {c.vocab_size}, D = {self.D}, S = {self.S}, EDIM = {c.embedding_dim}, CAP = {c.context_len};')
        w(f'constexpr int IT = {getattr(c.residual, "sinkhorn_iters", 1)}, NPL = {max(n_ple, 1)}, PD = {pd}, NO = {max(len(self.owners), 1)};')
        w(f'constexpr float EPS = {c.norm_eps!r}f;')
        w('template <class T> const T* to_device(const T* host, size_t bytes) {')
        w('  void* d; CUDA_CHECK(cudaMalloc(&d, bytes)); CUDA_CHECK(cudaMemcpy(d, host, bytes, cudaMemcpyHostToDevice)); return static_cast<const T*>(d);')
        w('}')
        w('float* dev(size_t n) { void* d; CUDA_CHECK(cudaMalloc(&d, n * sizeof(float))); CUDA_CHECK(cudaMemset(d, 0, n * sizeof(float))); return static_cast<float*>(d); }')
        w('struct MhcW { Mat<F32> w; const float* alpha; const float* bias; };')
        w('struct Weights {')
        for d in decl:
            w('  ' + d)
        w('};')
        w('void init_weights(Weights& w, const uint8_t* base) {')
        for s in init:
            w('  ' + s)
        w('}')
        w('struct Ctx {')
        w('  cudaStream_t st; uint8_t* blob; Weights w; int32_t* ids; int *sel; float *wgt;')
        w('  float *x, *xk, *x2, *li, *h, *pre, *post, *res, *scr, *emb, *orig, *q, *k, *v, *att, *o, *hidden, *pg, *g2, *po;')
        w('  float *pproj, *plookup, *ple_in, *y, *logits, *cos, *sin; float *kc[NO], *vc[NO];')
        for i, layer in enumerate(layers):
            if layer.attn:
                w(f'  int* win{i};')
        w('};')
        w('void run(Ctx& c, int T, int pos0, int want) {')
        w('  cudaStream_t st = c.st;')
        w('  const Weights& W = c.w;')
        w('  int Tc = T, p0 = pos0, prow0 = 0, pstep = 1;')
        w('  (void)p0; (void)prow0; (void)pstep;')
        w(f'  gather_k<{self.fmt("embed")}><<<T, 128, 0, st>>>(W.embed, c.ids, EDIM, c.emb);')
        w(f'  gemm<{self.fmt("embproj")}, EDIM>(st, W.embproj, D, c.emb, EDIM, T, c.orig, D);')
        w('  init_state_k<<<T, 128, 0, st>>>(c.orig, S, D, c.x);')
        if self.ple:
            w(f'  gemm<{self.fmt("ple_proj")}, D>(st, W.ple_proj, NPL * PD, c.orig, D, T, c.pproj, NPL * PD);')
            w(f'  gather_k<{self.fmt("ple_table")}><<<T, 128, 0, st>>>(W.ple_table, c.ids, NPL * PD, c.plookup);')
            w(f'  ple_in_k<NPL, PD><<<dim3(T, NPL), 128, 0, st>>>(c.pproj, c.plookup, W.ple_norm, EPS, {c.dim ** -.5!r}f, c.ple_in);')
        if not self.owners:
            w('  if (!want) { CUDA_CHECK(cudaStreamSynchronize(st)); return; }')
            w('  copy(st, c.x, c.x + (size_t)(Tc - 1) * S * D, (size_t)S * D);')
            w('  p0 += Tc - 1; prow0 += Tc - 1; Tc = 1;')
        for i, layer in enumerate(layers):
            w(f'  // ---- layer {i}: {layer.type}')
            self.emit_layer(i, layer, last_owner)
        mhc = int(self.mhc)
        hc = 'W.hc_w, W.hc_a, W.hc_b' if self.mhc else 'Mat<F32>{nullptr}, nullptr, nullptr'
        w(f'  head_k<S, D, EDIM, {mhc}><<<1, 256, 0, st>>>(c.x, {hc}, W.final_norm, W.dense, W.dense_b, W.ln_w, W.ln_b, EPS, c.y);')
        w(f'  gemm<{self.fmt("embed")}, EDIM>(st, W.embed, V, c.y, EDIM, 1, c.logits, V, W.dec_b);')
        w('}')
        w('}  // namespace')
        w('extern "C" {')
        w('void* v0id_create(const uint8_t* host_blob, size_t blob_bytes, int device) {')
        w('  CUDA_CHECK(cudaSetDevice(device));')
        w('  Ctx* c = new Ctx();')
        w('  CUDA_CHECK(cudaStreamCreate(&c->st));')
        w('  CUDA_CHECK(cudaMalloc(&c->blob, blob_bytes));')
        w('  CUDA_CHECK(cudaMemcpy(c->blob, host_blob, blob_bytes, cudaMemcpyHostToDevice));')
        w('  init_weights(c->w, c->blob);')
        if c.max_window:
            w(f'  c->cos = reinterpret_cast<float*>(c->blob + {e["cos"]["off"]}); c->sin = reinterpret_cast<float*>(c->blob + {e["sin"]["off"]});')
        for j, i in enumerate(self.owners):
            a = layers[i].attn
            slots = self.c.context_len // self.every[i] + 1
            w(f'  c->kc[{j}] = dev((size_t){a.kv_heads} * {slots} * {a.head_dim}); c->vc[{j}] = dev((size_t){a.kv_heads} * {slots} * {a.head_dim});')
        for i, layer in enumerate(layers):
            if layer.attn:
                ws = ', '.join(map(str, layer.attn.windows))
                w(f'  {{ int hw[] = {{{ws}}}; c->win{i} = const_cast<int*>(to_device(hw, sizeof(hw))); }}')
        sizes = {'x': f'kMaxT * {sd}', 'xk': f'kMaxT * {sd}', 'x2': f'kMaxT * {sd}', 'li': f'kMaxT * D', 'h': 'kMaxT * D', 'pre': f'kMaxT * S',
                 'post': 'kMaxT * S', 'res': 'kMaxT * S * S', 'scr': 'kMaxT * D', 'emb': 'kMaxT * EDIM', 'orig': 'kMaxT * D',
                 'q': f'kMaxT * {hq}', 'att': f'kMaxT * {hq}', 'k': f'kMaxT * {hkv}', 'v': f'kMaxT * {hkv}', 'o': 'kMaxT * D',
                 'hidden': f'(size_t){ne_max} * kMaxT * {h_max}', 'pg': 'kMaxT * S * PD', 'g2': 'kMaxT * S * PD',
                 'po': 'kMaxT * S * D', 'pproj': 'kMaxT * NPL * PD', 'plookup': 'kMaxT * NPL * PD',
                 'ple_in': 'kMaxT * NPL * PD', 'y': 'EDIM', 'logits': 'V'}
        for name, size in sizes.items():
            w(f'  c->{name} = dev((size_t)({size}));')
        w('  CUDA_CHECK(cudaMalloc(&c->ids, kMaxT * sizeof(int32_t)));')
        w(f'  CUDA_CHECK(cudaMalloc(&c->sel, (size_t)kMaxT * {ne_max} * sizeof(int))); CUDA_CHECK(cudaMalloc(&c->wgt, (size_t)kMaxT * {ne_max} * sizeof(float)));')
        w('  return c;')
        w('}')
        w('int v0id_forward(void* ctx, const int32_t* ids, int T, int pos0, int want, float* logits) {')
        w('  Ctx& c = *static_cast<Ctx*>(ctx);')
        w('  if (T < 1 || T > kMaxT || pos0 < 0 || pos0 + T > CAP) return 1;   // out of range: nothing is touched')
        w('  CUDA_CHECK(cudaMemcpyAsync(c.ids, ids, T * sizeof(int32_t), cudaMemcpyHostToDevice, c.st));')
        w('  run(c, T, pos0, want);')
        w('  if (want) CUDA_CHECK(cudaMemcpyAsync(logits, c.logits, V * sizeof(float), cudaMemcpyDeviceToHost, c.st));')
        w('  CUDA_CHECK(cudaStreamSynchronize(c.st));')
        w('  CUDA_CHECK(cudaGetLastError());')
        w('  return 0;')
        w('}')
        w('}')
        return '\n'.join(self.lines) + '\n'


class CudaSession(Session):
    abi = 'cuda'

    def __init__(self, cfg, layout, lib_path, device):
        super().__init__()
        self.lib_path = lib_path
        self.capacity, self.chunk = cfg.context_len, 128
        self.layout, self.vocab = layout, cfg.vocab_size
        self.lib = ctypes.CDLL(lib_path)
        self.lib.v0id_create.restype = ctypes.c_void_p
        self.lib.v0id_create.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        self.lib.v0id_forward.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        self.lib.v0id_forward.restype = ctypes.c_int
        self.blob = layout.data
        self.ctx = self.lib.v0id_create(self.blob.ctypes.data, self.blob.nbytes, device)
        self.logits = np.zeros(self.vocab, np.float32)

    def _forward(self, ids, pos0, want_logits):
        ids = np.ascontiguousarray(ids, np.int32)
        if self.lib.v0id_forward(self.ctx, ids.ctypes.data, len(ids), pos0, int(want_logits), self.logits.ctypes.data):
            raise ValueError('v0id_forward: token count or positions out of range')
        return self.logits.copy() if want_logits else np.empty(0, np.float32)


def build(cfg, state, bundle_path, device=0, rebuild=False, **_):
    layout = Layout(cfg, state)
    source = CudaGen(cfg, layout).generate()
    arch = device_arch(device)
    cc = nvcc()
    flags = ['-O3', '-std=c++17', '-shared', '-ccbin', host_compiler(), '-Xcompiler', '-fPIC', f'-arch={arch}', '--expt-relaxed-constexpr', '-lineinfo',
             f'-I{PRIMITIVES}']
    key = digest(source, read_tree(PRIMITIVES, ('.cuh',)), ' '.join(flags))
    lib = compile_cached(kernel_dir(bundle_path), f'cuda_{key}', source, 'cu',
                         lambda src, out: [cc, *flags, src, '-o', out], rebuild)
    return CudaSession(cfg, layout, lib, device)
