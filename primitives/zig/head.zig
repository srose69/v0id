//! Read-out, final norm and the ALBERT head vector.
const base = @import("base.zig");
const gemm = @import("gemm.zig");
const norm = @import("norm.zig");
const fl = base.fl;
const sigmoid1 = base.sigmoid1;
const gelu1 = base.gelu1;
const Mat = gemm.Mat;
const gemmRows = gemm.gemmRows;
const rmsnormRows = norm.rmsnormRows;

/// Last row: mHC read-out (or the single stream), final RMSNorm, dense, GELU, LayerNorm -> y[E].
pub fn headVector(comptime S: usize, comptime D: usize, comptime E: usize, comptime mhc: bool, hc_w: Mat(.f32), hc_a: [*]const f32, hc_b: [*]const f32, final_norm: [*]const f32, dense: Mat(.f32), dense_b: [*]const f32, ln_w: [*]const f32, ln_b: [*]const f32, eps: f32, x: [*]const f32, tmp_nx: [*]f32, tmp_h: [*]f32, tmp_hn: [*]f32, y: [*]f32) void {
    if (mhc) {
        var ss: f32 = 0;
        for (0..S * D) |j| ss += x[j] * x[j];
        const r = 1.0 / @sqrt(ss / fl(S * D) + eps);
        for (0..S * D) |j| tmp_nx[j] = x[j] * r;
        var lg: [S]f32 = undefined;
        gemmRows(.f32, S * D, hc_w, 0, S, tmp_nx, S * D, 1, &lg, S, null, 0);
        for (0..D) |j| tmp_h[j] = 0;
        for (0..S) |s| {
            const g = sigmoid1(hc_a[0] * lg[s] + hc_b[s]);
            for (0..D) |j| tmp_h[j] += g * x[s * D + j];
        }
    } else {
        for (0..D) |j| tmp_h[j] = x[j];
    }
    rmsnormRows(D, tmp_h, final_norm, 1, eps, tmp_hn);
    gemmRows(.f32, D, dense, 0, E, tmp_hn, D, 1, y, E, dense_b, 0);
    var mean: f32 = 0;
    for (0..E) |j| {
        y[j] = gelu1(y[j]);
        mean += y[j];
    }
    mean /= fl(E);
    var variance: f32 = 0;
    for (0..E) |j| variance += (y[j] - mean) * (y[j] - mean);
    const inv = 1.0 / @sqrt(variance / fl(E) + eps);
    for (0..E) |j| y[j] = (y[j] - mean) * inv * ln_w[j] + ln_b[j];
}
