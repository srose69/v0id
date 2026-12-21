"""Zig backend: generates one main.zig per model config (every size a comptime constant, layers
unrolled, weight offsets literal), compiles it with `zig build-lib -O ReleaseFast -mcpu=native`
together with primitives/zig/v0id.zig and loads the shared library. Same C ABI and session as the
C++ backend; kernels read NVFP4 / fp16 / fp32 weights directly and masks as bits.
"""
import os
import re
import shutil
import subprocess
import sys

from . import ROOT
from .build import build_lock, digest, kernel_dir, read_tree
from .cpp import FMT, CppSession, Gen, cpu_signature
from .layout import Layout

PRIMITIVES = os.path.join(ROOT, 'primitives', 'zig')
ZF = {'f32': '.f32', 'f16': '.f16', 'q4': '.q4'}


def zig_command():
    if os.environ.get('ZIG') and shutil.which(os.environ['ZIG']):
        return [shutil.which(os.environ['ZIG'])]
    if shutil.which('zig'):
        return ['zig']
    probe = subprocess.run([sys.executable, '-m', 'ziglang', 'version'], capture_output=True, text=True)
    if probe.returncode == 0:
        return [sys.executable, '-m', 'ziglang']
    raise RuntimeError('zig not found: pip install ziglang (or set ZIG)')


class ZigGen(Gen):
    mt = False       # WebAssembly threads: begin / finish instead of one blocking call, plus the worker entry points

    def zf(self, key):
        return ZF[self.e[key]['fmt']]

    def mat_init(self, key):
        e = self.e[key]
        if e['fmt'] == 'q4':
            return (f'.{{ .codes = base + {e["off"]}, .scales = base + {e["soff"]}, '
                    f'.lut = @ptrCast(@alignCast(base + {e["loff"]})) }}')
        return f'.{{ .w = @ptrCast(@alignCast(base + {e["off"]})) }}'

    def vec_init(self, key):
        return f'@ptrCast(@alignCast(base + {self.e[key]["off"]}))'

    def mtype(self, key):
        return f'v.Mat({self.zf(key)})'

    # ---------------------------------------------------------------- weights
    def weights(self):
        c, e = self.c, self.e
        decl, init = [], []
        for key, val in e.items():
            if key.endswith(('_a', '_b')) and key[:-2] in self.tags and val['t'] == 'vec':
                continue
            if key.endswith('_w') and key[:-2] in self.tags:
                tag = key[:-2]
                if self.mhc:
                    decl.append(f'{tag}: v.MhcW,')
                    init.append(f'w.{tag} = .{{ .w = {self.mat_init(key)}, .alpha = {self.vec_init(tag + "_a")}, .bias = {self.vec_init(tag + "_b")} }};')
                else:
                    decl.append(f'{tag}_w: {self.mtype(key)}, {tag}_b: [*]const f32,')
                    init.append(f'w.{tag}_w = {self.mat_init(key)}; w.{tag}_b = {self.vec_init(tag + "_b")};')
                continue
            if self.is_expert(key):
                continue
            if val['t'] == 'vec':
                decl.append(f'{key}: [*]const f32,')
                init.append(f'w.{key} = {self.vec_init(key)};')
            elif val['t'] == 'mat':
                decl.append(f'{key}: {self.mtype(key)},')
                init.append(f'w.{key} = {self.mat_init(key)};')
        for i in range(len(c.layers)):
            f, n_exp, shared, ne, topk = self.ffn_info(i)
            fw, fd = self.zf(f'l{i}_x0w'), self.zf(f'l{i}_x0d')
            decl.append(f'l{i}_ex: v.Experts({fw}, {fd}, {ne}),')
            for x in range(ne):
                init.append(f'w.l{i}_ex.w[{x}] = {self.mat_init(f"l{i}_x{x}w")};')
                init.append(f'w.l{i}_ex.down[{x}] = {self.mat_init(f"l{i}_x{x}d")};')
                init.append(f'w.l{i}_ex.bits[{x}] = base + {e[f"l{i}_x{x}b"]["off"]};')
        return decl, init

    # ---------------------------------------------------------------- token schedules, loops
    def trim_last_row(self):
        self.w('std.mem.copyForwards(f32, P.x[0 .. S * D], (P.x + (Tc - 1) * S * D)[0 .. S * D]);')
        self.w('p0 += Tc - 1; prow0 += Tc - 1; Tc = 1;')

    def sched_begin(self, i):
        self.w('{')
        self.w(f'const ev: usize = {self.every[i]};')
        self.w(f'const first: usize = ({self.offset[i]} + ev - (p0 % ev)) % ev;')
        self.w('const nk: usize = if (first < Tc) (Tc - first + ev - 1) / ev else 0;')
        self.w('if (nk > 0) {')
        self.w('for (0..nk) |j| @memcpy((P.xk + j * S * D)[0 .. S * D], (P.x + (first + j * ev) * S * D)[0 .. S * D]);')
        self.w('std.mem.swap([*]f32, &P.x, &P.xk);')
        self.w('const Tc_full = Tc;')
        self.w('const p0_full = p0;')
        self.w('const prow_full = prow0;')
        self.w('Tc = nk; p0 += first; prow0 += first; pstep = ev;')

    def sched_end(self):
        self.w('std.mem.swap([*]f32, &P.x, &P.xk);')
        self.w('for (0..Tc) |j| @memcpy((P.x + (first + j * ev) * S * D)[0 .. S * D], (P.xk + j * S * D)[0 .. S * D]);')
        self.w('Tc = Tc_full; p0 = p0_full; prow0 = prow_full; pstep = 1;')
        self.w('}')
        self.w('}')

    def loop_open(self, n):
        self.w(f'for (0..{n}) |_| {{')

    # ---------------------------------------------------------------- sublayer snippets
    def prepare(self, tag, norm):
        if self.mhc:
            self.w(f'v.mhcMaps(S, D, IT, W.{tag}, P.x, Tc, EPS, P.scr, P.pre, P.post, P.res);')
            self.w('v.mhcMix(S, D, P.pre, P.x, Tc, P.li);')
            self.w(f'v.rmsnormRows(D, P.li, W.{norm}, Tc, EPS, P.h);')
        else:
            self.w(f'v.rmsnormRows(D, P.x, W.{norm}, Tc, EPS, P.h);')

    def merge(self, tag, row, rows, branch):
        if self.mhc:
            self.w(f'v.mhcMerge(S, D, P.x + ({row}) * S * D, P.res + ({row}) * S * S, P.post + ({row}) * S, {branch}, {rows}, P.x2);')
        elif self.c.residual.type == 'gate':
            self.w(f'v.gateMerge(D, W.{tag}_w, W.{tag}_b, P.x + ({row}) * D, {branch}, {rows}, P.scr, P.x2);')
        else:
            self.w(f'v.plainMerge(D, P.x + ({row}) * D, {branch}, {rows}, P.x2);')
        self.w(f'@memcpy(P.x[0 .. ({rows}) * S * D], P.x2[0 .. ({rows}) * S * D]);')

    def attention(self, i, layer, last_owner):
        a = layer.attn
        f = f'l{i}'
        nw = len(a.windows)
        src = i if a.kv_from is None else a.kv_from
        H, KVH, HD = a.heads, a.kv_heads, a.head_dim
        owns = a.kv_from is None
        trim_inside = i == last_owner and self.mode[i] is None
        row0 = 'Tc - 1' if trim_inside else '0'
        o, kev, koff, caps = self.kv_source(i)
        wk, wv = (f'W.{f}_wk', f'W.{f}_wv') if owns else (f'W.{f}_wq', f'W.{f}_wq')
        fk, fv = (self.zf(f + '_wk'), self.zf(f + '_wv')) if owns else (self.zf(f + '_wq'),) * 2
        self.w('{')
        self.w(f'const r0: usize = {row0};')
        self.w('const Tq = Tc - r0;')
        self.prepare(f'{f}_ra', f'{f}_an')
        self.w(f'v.attnProject({self.zf(f + "_wq")}, {fk}, {fv}, D, {H}, {KVH}, {HD}, {"true" if owns else "false"}, &par, '
               f'W.{f}_wq, {wk}, {wv}, P.h, r0, Tc, Sh.q, Sh.k, Sh.v);')
        if owns:
            self.w(f'v.attnCache({KVH}, {HD}, {kev}, {koff}, &par, Sh.k, Sh.v, c.kc[{o}], c.vc[{o}], c.cos, c.sin, p0, pstep, {caps}, Tc);')
            if i == last_owner:
                self.w('if (!job.want) return;')
        gw, gb = (f'W.{f}_gw', f'W.{f}_gb') if nw > 1 else ('v.Mat(.f32){ .w = undefined }', 'undefined')
        self.w(f'v.attnCore(D, {H}, {KVH}, {HD}, {kev}, {koff}, &WIN{i}, &par, P.scores, Sh.q, c.kc[{o}], c.vc[{o}], c.cos, c.sin, {gw}, {gb}, P.h, r0, p0, pstep, {caps}, Tq, Sh.att);')
        self.w(f'v.pgemm({self.zf(f + "_wo")}, {H * HD}, &par, W.{f}_wo, D, Sh.att, {H * HD}, Tq, Sh.o, D, null, 8);')
        self.merge(f'{f}_ra', 'r0', 'Tq', 'Sh.o')
        if trim_inside:
            self.w('p0 += r0; prow0 += r0; Tc = Tq;')
        self.w('}')

    def ffn(self, i, layer):
        f = f'l{i}'
        fcfg, n_exp, shared, ne, topk = self.ffn_info(i)
        h = fcfg.hidden
        fw, fd = self.zf(f'{f}_x0w'), self.zf(f'{f}_x0d')
        self.w('{')
        self.prepare(f'{f}_rf', f'{f}_fn')
        router, bias = (f'W.{f}_router', f'W.{f}_rbias') if n_exp else ('v.Mat(.f32){ .w = undefined }', 'undefined')
        self.w(f'v.ffnRoute(D, {n_exp}, {topk}, {"true" if shared else "false"}, {ne}, {router}, {bias}, P.h, Tc, P.scr, &P.lists{i});')
        self.w(f'v.ffnExperts({fw}, {fd}, D, {h}, {ne}, {topk}, &par, &W.{f}_ex, &P.lists{i}, P.h, Tc, Sh.hidden, Sh.o);')
        self.merge(f'{f}_rf', '0', 'Tc', 'Sh.o')
        self.w('}')

    def ple_read(self, i):
        if i not in self.ple_slot:
            return
        f, slot = f'l{i}', self.ple_slot[i]
        self.w(f'v.pleRead({self.zf(f + "_pg")}, {self.zf(f + "_po")}, D, PD, S, NPL, &par, W.{f}_pg, W.{f}_po, W.{f}_pn, P.x, Tc, '
               f'P.ple_in, {slot}, prow0, pstep, EPS, Sh.pg, P.g2, Sh.po, P.x2);')

    # ---------------------------------------------------------------- main.zig
    def generate(self):
        c, e = self.c, self.e
        layers = c.layers
        self.tags = {k[:-2] for k in e if k.endswith('_w') and (k[:-2].endswith(('_ra', '_rf')))}
        n_ple, pd = len(self.ple), c.ple_dim or 16
        sd = self.S * self.D
        n_mhc = self.S * (self.S + 2)
        scr = max(sd + n_mhc if self.mhc else self.D, self.D, max((self.ffn_info(i)[1] for i in range(len(layers))), default=1))
        hq = max((l.attn.heads * l.attn.head_dim for l in layers if l.attn), default=8)
        hkv = max((l.attn.kv_heads * l.attn.head_dim for l in layers if l.attn), default=8)
        ne_max = max(self.ffn_info(i)[3] for i in range(len(layers)))
        h_max = max(l.ffn.hidden for l in layers)
        max_win = min(c.context_len, max(c.max_window, 16))
        last_owner = self.owners[-1] if self.owners else -1
        decl, init = self.weights()
        w = self.w
        w('// Generated by dynamik/zig.py. Do not edit; delete to rebuild.')
        w('const std = @import("std");')
        w('const v = @import("v0id.zig");')
        w(f'const V: usize = {c.vocab_size};')
        w(f'const D: usize = {self.D};')
        w(f'const S: usize = {self.S};')
        w(f'const EDIM: usize = {c.embedding_dim};')
        w(f'const CAP: usize = {c.context_len};')
        w(f'const IT: usize = {getattr(c.residual, "sinkhorn_iters", 1)};')
        w(f'const NPL: usize = {max(n_ple, 1)};')
        w(f'const PD: usize = {pd};')
        w(f'const NO: usize = {max(len(self.owners), 1)};')
        w(f'const EPS: f32 = {c.norm_eps!r};')
        for i, layer in enumerate(layers):
            if layer.attn:
                w(f'const WIN{i} = [_]usize{{ {", ".join(map(str, layer.attn.windows))} }};')
        w('const Weights = struct {')
        for d in decl:
            w('    ' + d)
        w('};')
        w('fn initWeights(base: [*]const u8) Weights {')
        w('    var w: Weights = undefined;')
        for s in init:
            w('    ' + s)
        w('    return w;')
        w('}')
        w('const Shared = struct { q: [*]f32, k: [*]f32, v: [*]f32, att: [*]f32, o: [*]f32, hidden: [*]f32, pg: [*]f32, po: [*]f32, pproj: [*]f32 };')
        w('const Priv = struct {')
        w('    x: [*]f32, xk: [*]f32, x2: [*]f32, li: [*]f32, h: [*]f32, pre: [*]f32, post: [*]f32, res: [*]f32, scr: [*]f32, emb: [*]f32, orig: [*]f32,')
        w('    ple_in: [*]f32, g2: [*]f32, lookup: [*]f32, scores: [*]f32, y: [*]f32, nx: [*]f32, hh: [*]f32, hn: [*]f32,')
        for i in range(len(layers)):
            _, _, _, ne, topk = self.ffn_info(i)
            w(f'    lists{i}: v.FfnLists({ne}, {topk}),')
        w('};')
        w('const Ctx = struct {')
        w('    pool: v.Pool, w: Weights, sh: Shared, priv: []*Priv, job: Job = undefined,')
        w('    kc: [NO][*]f32, vc: [NO][*]f32, cos: [*]const f32, sin: [*]const f32,')
        w('};')
        w('const Job = struct { c: *Ctx, ids: [*]const i32, T: usize, pos0: usize, want: bool, logits: [*]f32 };')
        w('')
        w('fn forwardThread(job: *const Job, tid: usize) void {')
        w('    const c = job.c;')
        w('    var par = v.Par{ .pool = &c.pool, .tid = tid };')
        w('    const P = c.priv[tid];')
        w('    const Sh = &c.sh;')
        w('    const W = &c.w;')
        w('    const T = job.T;')
        w('    var Tc: usize = T;')
        w('    var p0: usize = job.pos0;')
        w('    var prow0: usize = 0;')
        w('    var pstep: usize = 1;')
        w('    _ = &Tc; _ = &p0; _ = &prow0; _ = &pstep;')
        w(f'    for (0..T) |t| v.gatherRow({self.zf("embed")}, W.embed, @intCast(job.ids[t]), P.emb + t * EDIM, EDIM);')
        w(f'    v.gemmRows({self.zf("embproj")}, EDIM, W.embproj, 0, D, P.emb, EDIM, T, P.orig, D, null, 0);')
        w('    for (0..T) |t| for (0..S) |s| @memcpy((P.x + (t * S + s) * D)[0..D], (P.orig + t * D)[0..D]);')
        if self.ple:
            w(f'    v.pgemm({self.zf("ple_proj")}, D, &par, W.ple_proj, NPL * PD, P.orig, D, T, Sh.pproj, NPL * PD, null, 8);')
            w(f'    for (0..T) |t| v.gatherRow({self.zf("ple_table")}, W.ple_table, @intCast(job.ids[t]), P.lookup + t * NPL * PD, NPL * PD);')
            w('    v.pleInputs(NPL, PD, D, T, Sh.pproj, P.lookup, W.ple_norm, EPS, P.ple_in);')
        if not self.owners:
            w('    if (!job.want) return;')
            w('    std.mem.copyForwards(f32, P.x[0 .. S * D], (P.x + (Tc - 1) * S * D)[0 .. S * D]);')
            w('    p0 += Tc - 1; prow0 += Tc - 1; Tc = 1;')
        for i, layer in enumerate(layers):
            w(f'    // ---- layer {i}: {layer.type}')
            self.emit_layer(i, layer, last_owner)
        w('    // ---- head')
        hc = ('W.hc_w, W.hc_a, W.hc_b' if self.mhc else 'v.Mat(.f32){ .w = undefined }, undefined, undefined')
        w(f'    v.headVector(S, D, EDIM, {"true" if self.mhc else "false"}, {hc}, W.final_norm, W.dense, W.dense_b, W.ln_w, W.ln_b, EPS, P.x, P.nx, P.hh, P.hn, P.y);')
        w(f'    v.pgemm({self.zf("embed")}, EDIM, &par, W.embed, V, P.y, EDIM, 1, job.logits, V, W.dec_b, 32);')
        w('}')
        w('')
        w('fn trampoline(arg: *anyopaque, tid: usize) void {')
        w('    const job: *const Job = @ptrCast(@alignCast(arg));')
        w('    forwardThread(job, tid);')
        w('}')
        w('')
        w('export fn v0id_create(base: [*]const u8, threads: c_int) ?*anyopaque {')
        w('    const c = v.gpa.create(Ctx) catch return null;')
        w('    const n: usize = @intCast(threads);')
        w('    c.pool = v.Pool{ .n = 1 };')
        w('    c.w = initWeights(base);')
        if c.max_window:
            w(f'    c.cos = @ptrCast(@alignCast(base + {e["cos"]["off"]}));')
            w(f'    c.sin = @ptrCast(@alignCast(base + {e["sin"]["off"]}));')
        else:
            w('    c.cos = @ptrCast(@alignCast(base)); c.sin = c.cos;')
        for j, i in enumerate(self.owners):
            a = layers[i].attn
            slots = self.c.context_len // self.every[i] + 1
            w(f'    c.kc[{j}] = v.allocF32({a.kv_heads} * {slots} * {a.head_dim}); c.vc[{j}] = v.allocF32({a.kv_heads} * {slots} * {a.head_dim});')
        if not self.owners:
            w('    c.kc[0] = v.allocF32(16); c.vc[0] = v.allocF32(16);')
        sh = {'q': f'v.kMaxT * {hq}', 'att': f'v.kMaxT * {hq}', 'k': f'v.kMaxT * {hkv}', 'v': f'v.kMaxT * {hkv}',
              'o': 'v.kMaxT * D', 'hidden': f'{ne_max} * v.kMaxT * {h_max}', 'pg': 'v.kMaxT * S * PD', 'po': 'v.kMaxT * S * D',
              'pproj': 'v.kMaxT * NPL * PD'}
        w('    c.sh = .{ ' + ', '.join(f'.{k} = v.allocF32({s})' for k, s in sh.items()) + ' };')
        w('    c.priv = v.gpa.alloc(*Priv, n) catch return null;')
        w('    for (c.priv) |*slot| {')
        w('        const p = v.gpa.create(Priv) catch return null;')
        sizes = {'x': 'v.kMaxT * S * D', 'xk': 'v.kMaxT * S * D', 'x2': 'v.kMaxT * S * D', 'li': 'v.kMaxT * D', 'h': 'v.kMaxT * D', 'pre': 'v.kMaxT * S',
                 'post': 'v.kMaxT * S', 'res': 'v.kMaxT * S * S', 'scr': f'v.kMaxT * {scr}', 'emb': 'v.kMaxT * EDIM',
                 'orig': 'v.kMaxT * D', 'ple_in': 'v.kMaxT * NPL * PD', 'g2': 'v.kMaxT * S * PD', 'lookup': 'v.kMaxT * NPL * PD',
                 'scores': f'{max_win} + 32', 'y': 'EDIM', 'nx': 'S * D', 'hh': 'D', 'hn': 'D'}
        fields = ', '.join(f'.{k} = v.allocF32({s})' for k, s in sizes.items())
        lists = ', '.join(f'.lists{i} = std.mem.zeroes(v.FfnLists({self.ffn_info(i)[3]}, {self.ffn_info(i)[4]}))' for i in range(len(layers)))
        w(f'        p.* = .{{ {fields}, {lists} }};')
        w('        slot.* = p;')
        w('    }')
        w('    c.pool.start(n);')
        w('    return c;')
        w('}')
        if self.mt:
            w('export fn v0id_forward_begin(ctx: ?*anyopaque, ids: [*]const i32, t: c_int, pos0: c_int, want: c_int, logits: [*]f32) c_int {')
            w('    const c: *Ctx = @ptrCast(@alignCast(ctx.?));')
            w('    if (t < 1 or t > v.kMaxT or pos0 < 0 or pos0 + t > CAP) return 1; // out of range: nothing is touched')
            w('    c.job = Job{ .c = c, .ids = ids, .T = @intCast(t), .pos0 = @intCast(pos0), .want = want != 0, .logits = logits };')
            w('    c.pool.begin(trampoline, &c.job);')
            w('    return 0;')
            w('}')
            w('export fn v0id_forward_finish(ctx: ?*anyopaque) void {')
            w('    const c: *Ctx = @ptrCast(@alignCast(ctx.?));')
            w('    c.pool.finish();')
            w('}')
            w('export fn v0id_worker_step(ctx: ?*anyopaque, tid: c_int) c_int {')
            w('    const c: *Ctx = @ptrCast(@alignCast(ctx.?));')
            w('    return if (c.pool.workerStep(@intCast(tid))) 1 else 0;')
            w('}')
            w('export fn v0id_pool_gen(ctx: ?*anyopaque) usize {')
            w('    const c: *Ctx = @ptrCast(@alignCast(ctx.?));')
            w('    return @intFromPtr(&c.pool.gen.raw);')
            w('}')
            w('export fn v0id_threads(ctx: ?*anyopaque) c_int {')
            w('    const c: *Ctx = @ptrCast(@alignCast(ctx.?));')
            w('    return @intCast(c.pool.n);')
            w('}')
        w('export fn v0id_forward(ctx: ?*anyopaque, ids: [*]const i32, t: c_int, pos0: c_int, want: c_int, logits: [*]f32) c_int {')
        w('    const c: *Ctx = @ptrCast(@alignCast(ctx.?));')
        w('    if (t < 1 or t > v.kMaxT or pos0 < 0 or pos0 + t > CAP) return 1; // out of range: nothing is touched')
        w('    var job = Job{ .c = c, .ids = ids, .T = @intCast(t), .pos0 = @intCast(pos0), .want = want != 0, .logits = logits };')
        w('    c.pool.run(trampoline, &job);')
        w('    return 0;')
        w('}')
        w('export fn v0id_destroy(ctx: ?*anyopaque) void {')
        w('    const c: *Ctx = @ptrCast(@alignCast(ctx.?));')
        w('    c.pool.stop();')
        w('}')
        return '\n'.join(self.lines) + '\n'


def build(cfg, state, bundle_path, threads=None, rebuild=False, **_):
    layout = Layout(cfg, state)
    source = ZigGen(cfg, layout).generate()
    zig = zig_command()
    flags = ['-dynamic', '-O', os.environ.get('V0ID_ZIG_MODE', 'ReleaseFast'), '-mcpu=native', '-lc', '--name', 'v0id']
    version = subprocess.run([*zig, 'version'], capture_output=True, text=True).stdout.strip()
    key = digest(source, read_tree(PRIMITIVES, ('.zig',)), version, ' '.join(flags), cpu_signature())
    folder = os.path.join(kernel_dir(bundle_path), f'zig_{key}')
    lib = os.path.join(folder, 'libv0id.so')
    with build_lock(folder):
        if rebuild or not os.path.exists(lib):
            os.makedirs(folder, exist_ok=True)
            for name in os.listdir(PRIMITIVES):
                if name.endswith('.zig'):
                    shutil.copy(os.path.join(PRIMITIVES, name), os.path.join(folder, name))
            with open(os.path.join(folder, 'main.zig'), 'w', encoding='utf-8') as stream:
                stream.write(source)
            done = subprocess.run([*zig, 'build-lib', *flags, 'main.zig', '-femit-bin=libv0id.so'], cwd=folder,
                                  capture_output=True, text=True)
            if done.returncode:
                raise RuntimeError(f'zig build failed:\n{done.stderr[-5000:]}')
    return CppSession(cfg, layout, lib, threads or min(os.cpu_count() or 1, 8))
