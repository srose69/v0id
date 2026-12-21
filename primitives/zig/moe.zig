//! SwiMGLU (1-bit masks) and the routed / dense FFN stages.
const std = @import("std");
const base = @import("base.zig");
const parx = @import("par.zig");
const gemm = @import("gemm.zig");
const kMaxT = base.kMaxT;
const V8 = base.V8;
const U8x = base.U8x;
const splat = base.splat;
const load8 = base.load8;
const store8 = base.store8;
const hsum = base.hsum;
const silu8 = base.silu8;
const sigmoid1 = base.sigmoid1;
const Par = parx.Par;
const Fmt = gemm.Fmt;
const Mat = gemm.Mat;
const loadBlock = gemm.loadBlock;
const prefetchRow = gemm.prefetchRow;
const prefetch_rows = gemm.prefetch_rows;
const gemmRows = gemm.gemmRows;

// ------------------------------------------------------------------ SwiMGLU and MoE
const lane_masks: [256]U8x = blk: {
    @setEvalBranchQuota(100_000);
    var t: [256]U8x = undefined;
    for (0..256) |b| {
        var v: [8]u32 = undefined;
        for (0..8) |i| v[i] = if ((b >> @intCast(i)) & 1 == 1) 0xFFFFFFFF else 0;
        t[b] = v;
    }
    break :blk t;
};

/// Eight hidden rows [j0, j0+8) of one SwiMGLU for TB tokens: t = sum_m silu(g_m) (full - g_m),
/// full = W x, g_m = (W * M_m) x; the masks are bits (row j, mask m, 8 weights per byte).
inline fn swimgluRows8(comptime F: Fmt, comptime K: usize, comptime TB: usize, m: Mat(F), bits: [*]const u8, j0: usize, xs: [TB][*]const f32, out: *[TB][8]f32) void {
    var fullv: [TB][8]f32 = undefined;
    var gv: [4][TB][8]f32 = undefined;
    for (0..8) |r| {
        const j = j0 + r;
        prefetchRow(F, K, m, j + prefetch_rows);
        const mb = bits + j * 4 * (K / 8);
        var full: [TB]V8 = @splat(splat(0));
        var g: [4][TB]V8 = @splat(@splat(splat(0)));
        var b: usize = 0;
        while (b < K / 16) : (b += 1) {
            const blk = loadBlock(F, K, m, j, b);
            const w = [2]V8{ blk.w0 * splat(blk.s), blk.w1 * splat(blk.s) };
            inline for (0..2) |half| {
                const c = b * 2 + half;
                var mk: [4]U8x = undefined;
                inline for (0..4) |mi| mk[mi] = lane_masks[mb[mi * (K / 8) + c]];
                inline for (0..TB) |t| {
                    const p = w[half] * load8(xs[t] + c * 8);
                    full[t] += p;
                    const pb: U8x = @bitCast(p);
                    inline for (0..4) |mi| g[mi][t] += @as(V8, @bitCast(pb & mk[mi]));
                }
            }
        }
        inline for (0..TB) |t| {
            fullv[t][r] = hsum(full[t]);
            inline for (0..4) |mi| gv[mi][t][r] = hsum(g[mi][t]);
        }
    }
    inline for (0..TB) |t| {
        const f = load8(&fullv[t]);
        var acc = splat(0);
        inline for (0..4) |mi| {
            const gm = load8(&gv[mi][t]);
            acc = base.mad(V8, silu8(gm), f - gm, acc);
        }
        store8(&out[t], acc);
    }
}

pub fn Experts(comptime FW: Fmt, comptime FD: Fmt, comptime NE: usize) type {
    return struct {
        w: [NE]Mat(FW),
        down: [NE]Mat(FD),
        bits: [NE][*]const u8,
    };
}

pub fn FfnLists(comptime NE: usize, comptime TOPK: usize) type {
    return struct {
        cnt: [NE]usize,
        rows: [NE][kMaxT]u16,
        wts: [NE][kMaxT]f32,
        pick: [kMaxT][if (TOPK > 0) TOPK else 1]u8,
    };
}

/// Routes tokens (E routed experts, TOPK each) and appends the shared expert (index E) if SHARED.
/// E == 0 is a dense FFN: one expert, all tokens, weight 1.
pub fn ffnRoute(comptime D: usize, comptime E: usize, comptime TOPK: usize, comptime SHARED: bool, comptime NE: usize, router: Mat(.f32), bias: [*]const f32, h: [*]const f32, T: usize, scratch: [*]f32, L: *FfnLists(NE, TOPK)) void {
    for (0..NE) |e| L.cnt[e] = 0;
    if (E > 0) {
        gemmRows(.f32, D, router, 0, E, h, D, T, scratch, E, null, 0);
        for (0..T) |t| {
            var s: [E]f32 = undefined;
            var sel: [E]f32 = undefined;
            var taken: [E]bool = @splat(false);
            var total: f32 = 0;
            for (0..E) |e| {
                s[e] = sigmoid1(scratch[t * E + e]);
                sel[e] = s[e] + bias[e];
            }
            for (0..TOPK) |k| {
                var best: usize = E;
                for (0..E) |e| {
                    if (!taken[e] and (best == E or sel[e] > sel[best])) best = e;
                }
                taken[best] = true;
                L.pick[t][k] = @intCast(best);
                total += s[best];
            }
            total = @max(total, 1e-9);
            for (0..TOPK) |k| {
                const e: usize = L.pick[t][k];
                L.rows[e][L.cnt[e]] = @intCast(t);
                L.wts[e][L.cnt[e]] = s[e] / total;
                L.cnt[e] += 1;
            }
        }
    }
    if (E == 0 or SHARED) {
        for (0..T) |t| {
            L.rows[NE - 1][t] = @intCast(t);
            L.wts[NE - 1][t] = 1.0;
        }
        L.cnt[NE - 1] = T;
    }
}

/// Stage 1 computes the hidden rows of every used expert, stage 2 the down projections and the
/// weighted sum into out[T][D]. `hidden` is shared scratch [NE][kMaxT][H].
pub fn ffnExperts(comptime FW: Fmt, comptime FD: Fmt, comptime D: usize, comptime H: usize, comptime NE: usize, comptime TOPK: usize, par: *Par, X: *const Experts(FW, FD, NE), L: *const FfnLists(NE, TOPK), h: [*]const f32, T: usize, hidden: [*]f32, out: [*]f32) void {
    comptime std.debug.assert(H % 16 == 0 and D % 16 == 0);
    const JB = H / 8;
    var first: [NE]usize = undefined;
    var items: usize = 0;
    for (0..NE) |e| {
        first[e] = items;
        if (L.cnt[e] > 0) items += JB;
    }
    const S1 = struct {
        X: *const Experts(FW, FD, NE),
        L: *const FfnLists(NE, TOPK),
        first: [NE]usize,
        h: [*]const f32,
        hidden: [*]f32,
        pub fn run(s: *const @This(), it: usize) void {
            var e: usize = 0;
            while (e + 1 < NE and !(s.L.cnt[e] > 0 and it >= s.first[e] and it < s.first[e] + JB)) e += 1;
            const jb = it - s.first[e];
            var i: usize = 0;
            while (i < s.L.cnt[e]) {
                if (i + 2 <= s.L.cnt[e]) {
                    var o: [2][8]f32 = undefined;
                    const xs = [2][*]const f32{ s.h + @as(usize, s.L.rows[e][i]) * D, s.h + @as(usize, s.L.rows[e][i + 1]) * D };
                    swimgluRows8(FW, D, 2, s.X.w[e], s.X.bits[e], jb * 8, xs, &o);
                    inline for (0..2) |t| @memcpy((s.hidden + (e * kMaxT + i + t) * H + jb * 8)[0..8], o[t][0..]);
                    i += 2;
                } else {
                    var o: [1][8]f32 = undefined;
                    const xs = [1][*]const f32{s.h + @as(usize, s.L.rows[e][i]) * D};
                    swimgluRows8(FW, D, 1, s.X.w[e], s.X.bits[e], jb * 8, xs, &o);
                    @memcpy((s.hidden + (e * kMaxT + i) * H + jb * 8)[0..8], o[0][0..]);
                    i += 1;
                }
            }
        }
    };
    par.pfor(items, 1, S1{ .X = X, .L = L, .first = first, .h = h, .hidden = hidden });
    const S2 = struct {
        X: *const Experts(FW, FD, NE),
        L: *const FfnLists(NE, TOPK),
        hidden: [*]const f32,
        T: usize,
        out: [*]f32,
        pub fn run(s: *const @This(), db: usize) void {
            var acc: [kMaxT][8]f32 = undefined;
            for (0..s.T) |t| acc[t] = @as([8]f32, @splat(0));
            var yb: [kMaxT * 8]f32 = undefined;
            for (0..NE) |e| {
                const cnt = s.L.cnt[e];
                if (cnt == 0) continue;
                gemmRows(FD, H, s.X.down[e], db * 8, db * 8 + 8, s.hidden + e * kMaxT * H, H, cnt, &yb, 8, null, db * 8);
                for (0..cnt) |i| {
                    const row: usize = s.L.rows[e][i];
                    for (0..8) |r| acc[row][r] += s.L.wts[e][i] * yb[i * 8 + r];
                }
            }
            for (0..s.T) |t| @memcpy((s.out + t * D + db * 8)[0..8], acc[t][0..]);
        }
    };
    par.pfor(D / 8, 1, S2{ .X = X, .L = L, .hidden = hidden, .T = T, .out = out });
}

