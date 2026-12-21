//! Vector helpers and math shared by every kernel (AVX2-width @Vector(8, f32)).
const std = @import("std");
const linux = std.os.linux;

pub const kMaxT: usize = 128; // token rows per forward call
pub const V8 = @Vector(8, f32);
pub const U8x = @Vector(8, u32);
pub const I8x = @Vector(8, i32);
pub const Sh5 = @Vector(8, u5);

pub inline fn fl(comptime n: usize) f32 {
    return @floatFromInt(n);
}
pub inline fn splat(x: f32) V8 {
    return @splat(x);
}
pub inline fn usplat(x: u32) U8x {
    return @splat(x);
}
pub inline fn load8(p: [*]const f32) V8 {
    return @as(*align(1) const V8, @ptrCast(p)).*;
}
pub inline fn store8(p: [*]f32, v: V8) void {
    @as(*align(1) V8, @ptrCast(p)).* = v;
}
pub inline fn hsum(v: V8) f32 {
    const lo = @shuffle(f32, v, undefined, [4]i32{ 0, 1, 2, 3 });
    const hi = @shuffle(f32, v, undefined, [4]i32{ 4, 5, 6, 7 });
    const s4 = lo + hi;
    const a = @shuffle(f32, s4, undefined, [2]i32{ 0, 1 });
    const b = @shuffle(f32, s4, undefined, [2]i32{ 2, 3 });
    const s2 = a + b;
    return s2[0] + s2[1];
}

/// exp(x), ~1e-7 relative error (Cephes polynomial).
pub inline fn exp8(x0: V8) V8 {
    var x = @min(@max(x0, splat(-88.3762626647949)), splat(88.3762626647949));
    const fx = @floor(@mulAdd(V8, x, splat(1.44269504088896341), splat(0.5)));
    x = @mulAdd(V8, -fx, splat(0.693359375), x);
    x = @mulAdd(V8, -fx, splat(-2.12194440e-4), x);
    const z = x * x;
    var y = splat(1.9875691500e-4);
    y = @mulAdd(V8, y, x, splat(1.3981999507e-3));
    y = @mulAdd(V8, y, x, splat(8.3334519073e-3));
    y = @mulAdd(V8, y, x, splat(4.1665795894e-2));
    y = @mulAdd(V8, y, x, splat(1.6666665459e-1));
    y = @mulAdd(V8, y, x, splat(5.0000001201e-1));
    y = @mulAdd(V8, y, z, x) + splat(1.0);
    const e: I8x = @intFromFloat(fx);
    const sh: Sh5 = @splat(23);
    const bits: U8x = @bitCast((e + @as(I8x, @splat(127))) << sh);
    return y * @as(V8, @bitCast(bits));
}
pub inline fn sigmoid8(x: V8) V8 {
    return splat(1.0) / (splat(1.0) + exp8(-x));
}
pub inline fn silu8(x: V8) V8 {
    return x * sigmoid8(x);
}
pub inline fn gelu8(x: V8) V8 {
    const x3 = x * x * x;
    var u = splat(0.7978845608028654) * @mulAdd(V8, splat(0.044715), x3, x);
    u = @min(@max(u, splat(-10.0)), splat(10.0));
    const e = exp8(u + u);
    const t = (e - splat(1.0)) / (e + splat(1.0));
    return splat(0.5) * x * (splat(1.0) + t);
}
pub inline fn sigmoid1(x: f32) f32 {
    return 1.0 / (1.0 + @exp(-x));
}
pub inline fn gelu1(x: f32) f32 {
    return 0.5 * x * (1.0 + std.math.tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)));
}


pub fn allocF32(n: usize) [*]f32 {
    const mem = std.heap.page_allocator.alignedAlloc(f32, .@"64", if (n == 0) 16 else n) catch unreachable;
    @memset(mem, 0);
    return mem.ptr;
}

