//! Per-layer embeddings: inputs and the gated read after a layer.
const base = @import("base.zig");
const parx = @import("par.zig");
const gemm = @import("gemm.zig");
const norm = @import("norm.zig");
const fl = base.fl;
const load8 = base.load8;
const store8 = base.store8;
const gelu8 = base.gelu8;
const Par = parx.Par;
const Fmt = gemm.Fmt;
const Mat = gemm.Mat;
const pgemm = gemm.pgemm;
const rmsnormRows = norm.rmsnormRows;
const addInto = norm.addInto;

// ------------------------------------------------------------------ PLE and head
/// ple_in[t][l] = (rmsnorm(proj * dim^-1/2) * w + lookup * sqrt(PD)) / sqrt(2).
pub fn pleInputs(comptime NPL: usize, comptime PD: usize, comptime D: usize, T: usize, proj: [*]const f32, lookup: [*]const f32, w: [*]const f32, eps: f32, out: [*]f32) void {
    const dim_scale: f32 = 1.0 / @sqrt(fl(D));
    const look_scale: f32 = @sqrt(fl(PD));
    const inv_sqrt2: f32 = 0.70710678118654752;
    for (0..T) |t| for (0..NPL) |l| {
        const pr = proj + (t * NPL + l) * PD;
        var ss: f32 = 0;
        for (0..PD) |j| {
            const v = pr[j] * dim_scale;
            ss += v * v;
        }
        const r = 1.0 / @sqrt(ss / fl(PD) + eps);
        for (0..PD) |j| out[(t * NPL + l) * PD + j] = (pr[j] * dim_scale * r * w[j] + lookup[(t * NPL + l) * PD + j] * look_scale) * inv_sqrt2;
    };
}

/// x += RMSNorm(out_proj(gelu(gate(x)) * ple_in)) on every stream row.
pub fn pleRead(comptime FG: Fmt, comptime FO: Fmt, comptime D: usize, comptime PD: usize, comptime S: usize, comptime NPL: usize, par: *Par, pg: Mat(FG), po: Mat(FO), pn: [*]const f32, x: [*]f32, Tc: usize, ple_in: [*]const f32, slot: usize, prow0: usize, pstep: usize, eps: f32, sh_pg: [*]f32, g2: [*]f32, sh_po: [*]f32, tmp: [*]f32) void {
    pgemm(FG, D, par, pg, PD, x, D, Tc * S, sh_pg, PD, null, 8);
    for (0..Tc * S) |r| {
        const pl = ple_in + ((prow0 + (r / S) * pstep) * NPL + slot) * PD;
        var j: usize = 0;
        while (j < PD) : (j += 8) store8(g2 + r * PD + j, gelu8(load8(sh_pg + r * PD + j)) * load8(pl + j));
    }
    pgemm(FO, PD, par, po, D, g2, PD, Tc * S, sh_po, D, null, 8);
    rmsnormRows(D, sh_po, pn, Tc * S, eps, tmp);
    addInto(x, tmp, Tc * S * D);
}
