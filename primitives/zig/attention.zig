//! RoPE, softmax attention of one head, and the three parallel stages of an attention layer
//! (projections, K/V cache write, attention over every window with the timescale gate).
const std = @import("std");
const base = @import("base.zig");
const parx = @import("par.zig");
const gemm = @import("gemm.zig");
const V8 = base.V8;
const fl = base.fl;
const splat = base.splat;
const load8 = base.load8;
const store8 = base.store8;
const hsum = base.hsum;
const exp8 = base.exp8;
const Par = parx.Par;
const Fmt = gemm.Fmt;
const Mat = gemm.Mat;
const gemmRows = gemm.gemmRows;

// ------------------------------------------------------------------ attention
pub fn ropePairs(comptime HD: usize, v: [*]f32, cs: [*]const f32, sn: [*]const f32) void {
    for (0..HD / 2) |i| {
        const a = v[2 * i];
        const b = v[2 * i + 1];
        v[2 * i] = a * cs[i] - b * sn[i];
        v[2 * i + 1] = a * sn[i] + b * cs[i];
    }
}

/// Softmax attention of one query head over keys [start, end) of one kv head; out[HD] is overwritten.
pub fn attend(comptime HD: usize, q: [*]const f32, kc: [*]const f32, vc: [*]const f32, start: usize, end: usize, scores: [*]f32, out: [*]f32) void {
    comptime std.debug.assert(HD % 8 == 0 and HD <= 128);
    const NV = HD / 8;
    var qv: [NV]V8 = undefined;
    inline for (0..NV) |i| qv[i] = load8(q + i * 8);
    const n = end - start;
    if (n == 0) { // no visible key: the attention contributes zero
        inline for (0..NV) |i| store8(out + i * 8, splat(0));
        return;
    }
    var top: f32 = -1e30;
    const opts = std.builtin.PrefetchOptions{ .rw = .read, .locality = 3, .cache = .data };
    var p: usize = 0;
    while (p < n) : (p += 1) {
        const kp = kc + (start + p) * HD;
        if (p + 4 < n) @prefetch(kc + (start + p + 4) * HD, opts);
        var s = splat(0);
        inline for (0..NV) |i| s = base.mad(V8, qv[i], load8(kp + i * 8), s);
        scores[p] = hsum(s);
        top = @max(top, scores[p]);
    }
    const padded = (n + 7) & ~@as(usize, 7);
    p = n;
    while (p < padded) : (p += 1) scores[p] = -1e30;
    var sum = splat(0);
    p = 0;
    while (p < padded) : (p += 8) {
        const e = exp8(load8(scores + p) - splat(top));
        store8(scores + p, e);
        sum += e;
    }
    const inv = 1.0 / hsum(sum);
    var acc: [NV]V8 = @splat(splat(0));
    p = 0;
    while (p < n) : (p += 1) {
        const vp = vc + (start + p) * HD;
        if (p + 4 < n) @prefetch(vc + (start + p + 4) * HD, opts);
        const w = splat(scores[p] * inv);
        inline for (0..NV) |i| acc[i] = base.mad(V8, w, load8(vp + i * 8), acc[i]);
    }
    inline for (0..NV) |i| store8(out + i * 8, acc[i]);
}

/// Stage 1 of attention: q (rows r0.. of h), and k, v for all rows when this layer owns K/V.
pub fn attnProject(comptime FQ: Fmt, comptime FK: Fmt, comptime FV: Fmt, comptime D: usize, comptime H: usize, comptime KVH: usize, comptime HD: usize, comptime owns: bool, par: *Par, wq: Mat(FQ), wk: Mat(FK), wv: Mat(FV), h: [*]const f32, r0: usize, Tc: usize, q: [*]f32, k: [*]f32, v: [*]f32) void {
    const QB = H * HD / 8;
    const KB = KVH * HD / 8;
    const Ctx = struct {
        wq: Mat(FQ),
        wk: Mat(FK),
        wv: Mat(FV),
        h: [*]const f32,
        r0: usize,
        Tc: usize,
        q: [*]f32,
        k: [*]f32,
        v: [*]f32,
        pub fn run(s: *const @This(), it: usize) void {
            if (it < QB) {
                gemmRows(FQ, D, s.wq, it * 8, it * 8 + 8, s.h + s.r0 * D, D, s.Tc - s.r0, s.q, H * HD, null, 0);
            } else if (owns) {
                if (it < QB + KB) {
                    gemmRows(FK, D, s.wk, (it - QB) * 8, (it - QB) * 8 + 8, s.h, D, s.Tc, s.k, KVH * HD, null, 0);
                } else {
                    gemmRows(FV, D, s.wv, (it - QB - KB) * 8, (it - QB - KB) * 8 + 8, s.h, D, s.Tc, s.v, KVH * HD, null, 0);
                }
            }
        }
    };
    par.pfor(QB + (if (owns) 2 * KB else 0), 1, Ctx{ .wq = wq, .wk = wk, .wv = wv, .h = h, .r0 = r0, .Tc = Tc, .q = q, .k = k, .v = v });
}

/// Stage 2: rotate k and store k, v into the cache at positions p0..p0+Tc.
pub fn attnCache(comptime KVH: usize, comptime HD: usize, comptime KEV: usize, comptime KOFF: usize, par: *Par, k: [*]const f32, v: [*]const f32, kc: [*]f32, vc: [*]f32, cs: [*]const f32, sn: [*]const f32, p0: usize, pstep: usize, cap: usize, Tc: usize) void {
    const Ctx = struct {
        k: [*]const f32,
        v: [*]const f32,
        kc: [*]f32,
        vc: [*]f32,
        cs: [*]const f32,
        sn: [*]const f32,
        p0: usize,
        pstep: usize,
        cap: usize,
        pub fn run(s: *const @This(), it: usize) void {
            const t = it / KVH;
            const g = it % KVH;
            var kv: [HD]f32 = undefined;
            @memcpy(kv[0..], (s.k + t * KVH * HD + g * HD)[0..HD]);
            const pos = s.p0 + t * s.pstep;
            ropePairs(HD, &kv, s.cs + pos * (HD / 2), s.sn + pos * (HD / 2));
            const at = (g * s.cap + (pos - KOFF) / KEV) * HD;
            @memcpy((s.kc + at)[0..HD], kv[0..]);
            @memcpy((s.vc + at)[0..HD], (s.v + t * KVH * HD + g * HD)[0..HD]);
        }
    };
    par.pfor(Tc * KVH, 1, Ctx{ .k = k, .v = v, .kc = kc, .vc = vc, .cs = cs, .sn = sn, .p0 = p0, .pstep = pstep, .cap = cap });
}

/// Stage 3: attention per (query row, head) over every window, mixed by the gate when NW > 1.
pub fn attnCore(comptime D: usize, comptime H: usize, comptime KVH: usize, comptime HD: usize, comptime KEV: usize, comptime KOFF: usize, comptime windows: []const usize, par: *Par, priv_scores: [*]f32, q: [*]const f32, kc: [*]const f32, vc: [*]const f32, cs: [*]const f32, sn: [*]const f32, gw: Mat(.f32), gb: [*]const f32, h: [*]const f32, r0: usize, p0: usize, pstep: usize, cap: usize, Tq: usize, att: [*]f32) void {
    const NW = windows.len;
    const Ctx = struct {
        scores: [*]f32,
        q: [*]const f32,
        kc: [*]const f32,
        vc: [*]const f32,
        cs: [*]const f32,
        sn: [*]const f32,
        gw: Mat(.f32),
        gb: [*]const f32,
        h: [*]const f32,
        r0: usize,
        p0: usize,
        pstep: usize,
        cap: usize,
        att: [*]f32,
        pub fn run(s: *const @This(), it: usize) void {
            const tq = it / H;
            const hh = it % H;
            const t = s.r0 + tq;
            const qpos = s.p0 + t * s.pstep;
            const g = hh / (H / KVH);
            var qv: [HD]f32 = undefined;
            @memcpy(qv[0..], (s.q + (tq * H + hh) * HD)[0..HD]);
            ropePairs(HD, &qv, s.cs + qpos * (HD / 2), s.sn + qpos * (HD / 2));
            const scale: f32 = 1.0 / @sqrt(fl(HD));
            for (0..HD) |d| qv[d] *= scale;
            const kbase = s.kc + g * s.cap * HD;
            const vbase = s.vc + g * s.cap * HD;
            var ow: [NW][HD]f32 = undefined;
            const ke: usize = if (qpos >= KOFF) (qpos - KOFF) / KEV + 1 else 0; // cached slots at or before qpos
            inline for (0..NW) |wi| {
                const low = if (qpos + 1 > windows[wi]) qpos + 1 - windows[wi] else 0;
                const ks: usize = if (low <= KOFF) 0 else (low - KOFF + KEV - 1) / KEV;
                attend(HD, &qv, kbase, vbase, ks, @max(ks, ke), s.scores, &ow[wi]);
            }
            const dst = s.att + (tq * H + hh) * HD;
            if (NW == 1) {
                @memcpy(dst[0..HD], ow[0][0..]);
            } else {
                var gl: [NW]f32 = undefined;
                var top: f32 = -1e30;
                for (0..NW) |wi| {
                    var acc: f32 = s.gb[hh * NW + wi];
                    var tmp: [1]f32 = undefined;
                    gemmRows(.f32, D, s.gw, hh * NW + wi, hh * NW + wi + 1, s.h + t * D, D, 1, &tmp, 1, null, hh * NW + wi);
                    acc += tmp[0];
                    gl[wi] = acc;
                    top = @max(top, acc);
                }
                var sum: f32 = 0;
                for (0..NW) |wi| {
                    gl[wi] = @exp(gl[wi] - top);
                    sum += gl[wi];
                }
                for (0..HD) |d| {
                    var acc: f32 = 0;
                    for (0..NW) |wi| acc += gl[wi] / sum * ow[wi][d];
                    dst[d] = acc;
                }
            }
        }
    };
    _ = &priv_scores;
    par.pfor(Tq * H, 1, Ctx{ .scores = priv_scores, .q = q, .kc = kc, .vc = vc, .cs = cs, .sn = sn, .gw = gw, .gb = gb, .h = h, .r0 = r0, .p0 = p0, .pstep = pstep, .cap = cap, .att = att });
}

