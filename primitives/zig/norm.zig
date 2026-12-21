//! RMSNorm, manifold hyper-connections (mHC) and the plain / gated residual updates.
const base = @import("base.zig");
const gemm = @import("gemm.zig");
const V8 = base.V8;
const fl = base.fl;
const splat = base.splat;
const load8 = base.load8;
const store8 = base.store8;
const hsum = base.hsum;
const sigmoid8 = base.sigmoid8;
const sigmoid1 = base.sigmoid1;
const Mat = gemm.Mat;
const gemmRows = gemm.gemmRows;

// ------------------------------------------------------------------ norms and residuals
pub fn rmsnormRows(comptime D: usize, x: [*]const f32, w: [*]const f32, T: usize, eps: f32, out: [*]f32) void {
    var t: usize = 0;
    while (t < T) : (t += 1) {
        const xp = x + t * D;
        var s = splat(0);
        var j: usize = 0;
        while (j < D) : (j += 8) {
            const v = load8(xp + j);
            s = base.mad(V8, v, v, s);
        }
        const r = 1.0 / @sqrt(hsum(s) / fl(D) + eps);
        j = 0;
        while (j < D) : (j += 8) store8(out + t * D + j, load8(xp + j) * splat(r) * load8(w + j));
    }
}

pub const MhcW = struct { w: Mat(.f32), alpha: [*]const f32, bias: [*]const f32 };

/// pre/post [T][S], res [T][S][S] from the RMS-normalized flattened state.
pub fn mhcMaps(comptime S: usize, comptime D: usize, comptime ITERS: usize, m: MhcW, x: [*]const f32, T: usize, eps: f32, scratch: [*]f32, pre: [*]f32, post: [*]f32, res: [*]f32) void {
    const N = S * (S + 2);
    const SD = S * D;
    const normed = scratch;
    const dyn = scratch + T * SD;
    var t: usize = 0;
    while (t < T) : (t += 1) {
        const xp = x + t * SD;
        var s = splat(0);
        var j: usize = 0;
        while (j < SD) : (j += 8) {
            const v = load8(xp + j);
            s = base.mad(V8, v, v, s);
        }
        const r = 1.0 / @sqrt(hsum(s) / fl(SD) + eps);
        j = 0;
        while (j < SD) : (j += 8) store8(normed + t * SD + j, load8(xp + j) * splat(r));
    }
    gemmRows(.f32, SD, m.w, 0, N, normed, SD, T, dyn, N, null, 0);
    const seps: f32 = 1e-6;
    t = 0;
    while (t < T) : (t += 1) {
        const d = dyn + t * N;
        for (0..S) |s| {
            pre[t * S + s] = sigmoid1(m.alpha[0] * d[s] + m.bias[s]);
            post[t * S + s] = 2.0 * sigmoid1(m.alpha[1] * d[S + s] + m.bias[S + s]);
        }
        var a: [S][S]f32 = undefined;
        for (0..S) |i| {
            var top: f32 = -1e30;
            for (0..S) |j| {
                a[i][j] = m.alpha[2] * d[2 * S + i * S + j] + m.bias[2 * S + i * S + j];
                top = @max(top, a[i][j]);
            }
            var tot: f32 = 0;
            for (0..S) |j| {
                a[i][j] = @exp(a[i][j] - top);
                tot += a[i][j];
            }
            for (0..S) |j| a[i][j] = a[i][j] / tot + seps;
        }
        for (0..ITERS) |it| {
            if (it > 0) {
                for (0..S) |i| {
                    var tot: f32 = 0;
                    for (0..S) |j| tot += a[i][j];
                    for (0..S) |j| a[i][j] /= tot + seps;
                }
            }
            for (0..S) |j| {
                var tot: f32 = 0;
                for (0..S) |i| tot += a[i][j];
                for (0..S) |i| a[i][j] /= tot + seps;
            }
        }
        for (0..S) |i| for (0..S) |j| {
            res[(t * S + i) * S + j] = a[i][j];
        };
    }
}

pub fn mhcMix(comptime S: usize, comptime D: usize, pre: [*]const f32, x: [*]const f32, T: usize, out: [*]f32) void {
    for (0..T) |t| {
        var j: usize = 0;
        while (j < D) : (j += 8) {
            var acc = splat(0);
            inline for (0..S) |s| acc = base.mad(V8, splat(pre[t * S + s]), load8(x + (t * S + s) * D + j), acc);
            store8(out + t * D + j, acc);
        }
    }
}

/// out[t][o] = sum_i res[t][i][o] x[t][i] + post[t][o] branch[t]; out must not alias x.
pub fn mhcMerge(comptime S: usize, comptime D: usize, x: [*]const f32, res: [*]const f32, post: [*]const f32, branch: [*]const f32, T: usize, out: [*]f32) void {
    for (0..T) |t| {
        inline for (0..S) |o| {
            var j: usize = 0;
            while (j < D) : (j += 8) {
                var acc = splat(post[t * S + o]) * load8(branch + t * D + j);
                inline for (0..S) |i| acc = base.mad(V8, splat(res[(t * S + i) * S + o]), load8(x + (t * S + i) * D + j), acc);
                store8(out + (t * S + o) * D + j, acc);
            }
        }
    }
}

pub fn plainMerge(comptime D: usize, x: [*]const f32, branch: [*]const f32, T: usize, out: [*]f32) void {
    var i: usize = 0;
    while (i < T * D) : (i += 8) store8(out + i, load8(x + i) + load8(branch + i));
}

/// GTrXL output gate: x + sigmoid(W x + b) * branch.
pub fn gateMerge(comptime D: usize, gate: Mat(.f32), bias: [*]const f32, x: [*]const f32, branch: [*]const f32, T: usize, scratch: [*]f32, out: [*]f32) void {
    gemmRows(.f32, D, gate, 0, D, x, D, T, scratch, D, bias, 0);
    var i: usize = 0;
    while (i < T * D) : (i += 8) store8(out + i, base.mad(V8, sigmoid8(load8(scratch + i)), load8(branch + i), load8(x + i)));
}

pub fn addInto(x: [*]f32, y: [*]const f32, n: usize) void {
    var i: usize = 0;
    while (i < n) : (i += 8) store8(x + i, load8(x + i) + load8(y + i));
}

