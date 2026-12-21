//! Weight formats and row-dot kernels. Weights are read in their stored format (f32 / f16 / NVFP4)
//! and decoded in registers, never expanded in memory.
const std = @import("std");
const base = @import("base.zig");
const parx = @import("par.zig");
const V8 = base.V8;
const U8x = base.U8x;
const Sh5 = base.Sh5;
const splat = base.splat;
const usplat = base.usplat;
const load8 = base.load8;
const store8 = base.store8;
const hsum = base.hsum;
const Par = parx.Par;

// ------------------------------------------------------------------ weight formats
pub const Fmt = enum { f32, f16, q4 };

/// A [rows][K] row-major matrix in its stored format. q4: per row K/2 code bytes (byte b of a 16-block
/// holds element b in the low nibble and b+8 in the high one), one scale byte per 16, and a 256-entry
/// table lut[scale byte] = (block scale * amax) / (6 * scale_max).
pub fn Mat(comptime F: Fmt) type {
    return switch (F) {
        .f32 => struct { w: [*]const f32 },
        .f16 => struct { w: [*]const f16 },
        .q4 => struct { codes: [*]const u8, scales: [*]const u8, lut: [*]const f32 },
    };
}

pub inline fn e2m1(idx: U8x) V8 {
    const mag = idx & usplat(7);
    const sh1: Sh5 = @splat(1);
    const e = mag >> sh1;
    const m = mag & usplat(1);
    const sh23: Sh5 = @splat(23);
    const sh22: Sh5 = @splat(22);
    const normal = ((e + usplat(126)) << sh23) | (m << sh22);
    const small = m * usplat(0x3F000000); // 0 or 0.5
    const bits = @select(u32, e == usplat(0), small, normal);
    const sh28: Sh5 = @splat(28);
    const sign = (idx & usplat(8)) << sh28;
    return @bitCast(bits | sign);
}

pub const Blk = struct { w0: V8, w1: V8, s: f32 };

pub inline fn loadBlock(comptime F: Fmt, comptime K: usize, m: Mat(F), j: usize, b: usize) Blk {
    switch (F) {
        .f32 => {
            const p = m.w + j * K + b * 16;
            return .{ .w0 = load8(p), .w1 = load8(p + 8), .s = 1.0 };
        },
        .f16 => {
            const p = m.w + j * K + b * 16;
            const h0 = @as(*align(1) const @Vector(8, f16), @ptrCast(p)).*;
            const h1 = @as(*align(1) const @Vector(8, f16), @ptrCast(p + 8)).*;
            return .{ .w0 = @floatCast(h0), .w1 = @floatCast(h1), .s = 1.0 };
        },
        .q4 => {
            const bytes = @as(*align(1) const @Vector(8, u8), @ptrCast(m.codes + j * (K / 2) + b * 8)).*;
            const lo: U8x = bytes & @as(@Vector(8, u8), @splat(0x0F));
            const sh4: @Vector(8, u3) = @splat(4);
            const hi: U8x = (bytes >> sh4) & @as(@Vector(8, u8), @splat(0x0F));
            return .{ .w0 = e2m1(lo), .w1 = e2m1(hi), .s = m.lut[m.scales[j * (K / 16) + b]] };
        },
    }
}

pub inline fn prefetchRow(comptime F: Fmt, comptime K: usize, m: Mat(F), j: usize) void {
    const opts = std.builtin.PrefetchOptions{ .rw = .read, .locality = 3, .cache = .data };
    switch (F) {
        .f32 => {
            var o: usize = 0;
            while (o < K) : (o += 16) @prefetch(m.w + j * K + o, opts);
        },
        .f16 => {
            var o: usize = 0;
            while (o < K) : (o += 32) @prefetch(m.w + j * K + o, opts);
        },
        .q4 => {
            var o: usize = 0;
            while (o < K / 2) : (o += 64) @prefetch(m.codes + j * (K / 2) + o, opts);
            @prefetch(m.scales + j * (K / 16), opts);
        },
    }
}

/// Dot products of weight row j with TB token rows (the row is decoded once for all of them).
pub inline fn dotTile(comptime F: Fmt, comptime K: usize, comptime TB: usize, m: Mat(F), j: usize, x: [*]const f32, ldx: usize) [TB]f32 {
    comptime std.debug.assert(K % 16 == 0);
    var acc0: [TB]V8 = @splat(splat(0));
    var acc1: [TB]V8 = @splat(splat(0));
    var b: usize = 0;
    while (b < K / 16) : (b += 1) {
        const blk = loadBlock(F, K, m, j, b);
        inline for (0..TB) |t| {
            const xp = x + t * ldx + b * 16;
            if (F == .q4) {
                const p = @mulAdd(V8, blk.w0, load8(xp), blk.w1 * load8(xp + 8));
                acc0[t] = @mulAdd(V8, p, splat(blk.s), acc0[t]);
            } else {
                acc0[t] = @mulAdd(V8, blk.w0, load8(xp), acc0[t]);
                acc1[t] = @mulAdd(V8, blk.w1, load8(xp + 8), acc1[t]);
            }
        }
    }
    var out: [TB]f32 = undefined;
    inline for (0..TB) |t| out[t] = hsum(acc0[t] + acc1[t]);
    return out;
}

pub const prefetch_rows: usize = 2;

/// Rows [j0, j1) of W for T token rows; y[t*ldy + j - yoff] = W[j].x[t] (+ bias[j]).
pub fn gemmRows(comptime F: Fmt, comptime K: usize, m: Mat(F), j0: usize, j1: usize, x: [*]const f32, ldx: usize, T: usize, y: [*]f32, ldy: usize, bias: ?[*]const f32, yoff: usize) void {
    var j = j0;
    while (j < j1) : (j += 1) {
        prefetchRow(F, K, m, j + prefetch_rows);
        const bj: f32 = if (bias) |bp| bp[j] else 0.0;
        var t: usize = 0;
        while (t + 8 <= T) : (t += 8) {
            const o = dotTile(F, K, 8, m, j, x + t * ldx, ldx);
            inline for (0..8) |i| y[(t + i) * ldy + j - yoff] = o[i] + bj;
        }
        if (t + 4 <= T) {
            const o = dotTile(F, K, 4, m, j, x + t * ldx, ldx);
            inline for (0..4) |i| y[(t + i) * ldy + j - yoff] = o[i] + bj;
            t += 4;
        }
        if (t + 2 <= T) {
            const o = dotTile(F, K, 2, m, j, x + t * ldx, ldx);
            inline for (0..2) |i| y[(t + i) * ldy + j - yoff] = o[i] + bj;
            t += 2;
        }
        if (t < T) {
            const o = dotTile(F, K, 1, m, j, x + t * ldx, ldx);
            y[t * ldy + j - yoff] = o[0] + bj;
        }
    }
}

/// Parallel y = x W^T over all rows in blocks of `grain` rows.
pub fn pgemm(comptime F: Fmt, comptime K: usize, par: *Par, m: Mat(F), rows: usize, x: [*]const f32, ldx: usize, T: usize, y: [*]f32, ldy: usize, bias: ?[*]const f32, grain: usize) void {
    const Ctx = struct {
        m: Mat(F),
        rows: usize,
        x: [*]const f32,
        ldx: usize,
        T: usize,
        y: [*]f32,
        ldy: usize,
        bias: ?[*]const f32,
        grain: usize,
        pub fn run(s: *const @This(), b: usize) void {
            gemmRows(F, K, s.m, b * s.grain, @min(s.rows, (b + 1) * s.grain), s.x, s.ldx, s.T, s.y, s.ldy, s.bias, 0);
        }
    };
    par.pfor((rows + grain - 1) / grain, 1, Ctx{ .m = m, .rows = rows, .x = x, .ldx = ldx, .T = T, .y = y, .ldy = ldy, .bias = bias, .grain = grain });
}

pub fn gatherRow(comptime F: Fmt, m: Mat(F), id: usize, out: [*]f32, n: usize) void {
    switch (F) {
        .f32 => @memcpy(out[0..n], (m.w + id * n)[0..n]),
        .f16 => {
            var i: usize = 0;
            while (i < n) : (i += 8) {
                const h = @as(*align(1) const @Vector(8, f16), @ptrCast(m.w + id * n + i)).*;
                store8(out + i, @floatCast(h));
            }
        },
        .q4 => @compileError("embedding tables cannot be NVFP4"),
    }
}

