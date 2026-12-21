//! Vector helpers and math shared by every kernel (AVX2-width @Vector(8, f32)).
const std = @import("std");
const builtin = @import("builtin");

/// A bump allocator over the linear memory of a WebAssembly instance (memory.grow); nothing is ever freed. The runtime
/// allocates only while a model is created (weights, KV caches, scratch), from one thread, so this is all it needs, and
/// it works with shared memory, where the standard WebAssembly allocator does not.
const WasmBump = struct {
    var next: usize = 0; // the next free byte; 0 until the first call
    var end: usize = 0;

    const vtable: std.mem.Allocator.VTable = .{ .alloc = alloc, .resize = std.mem.Allocator.noResize, .remap = std.mem.Allocator.noRemap, .free = std.mem.Allocator.noFree };

    fn alloc(_: *anyopaque, len: usize, alignment: std.mem.Alignment, _: usize) ?[*]u8 {
        const page = 64 * 1024;
        if (next == 0) {
            end = @wasmMemorySize(0) * page;
            next = @intFromPtr(@extern([*]u8, .{ .name = "__heap_base" }));
        }
        const start = alignment.forward(next);
        const stop = start +| len;
        if (stop > end) {
            const pages = (stop - end + page - 1) / page;
            if (@wasmMemoryGrow(0, pages) < 0) return null;
            end += pages * page;
        }
        next = stop;
        return @ptrFromInt(start);
    }
};

/// The allocator of the runtime: pages from the OS, or the linear memory of a WebAssembly instance.
pub const gpa = if (builtin.cpu.arch.isWasm()) std.mem.Allocator{ .ptr = undefined, .vtable = &WasmBump.vtable } else std.heap.page_allocator;

pub const kMaxT: usize = 128; // token rows per forward call
pub const V8 = @Vector(8, f32);
pub const U8x = @Vector(8, u32);
pub const I8x = @Vector(8, i32);
pub const Sh5 = @Vector(8, u5);

/// a * b + c; WebAssembly has no fused multiply-add instruction (Zig would call a software fmaf), so there it is two operations.
pub inline fn mad(comptime T: type, a: T, b: T, c: T) T {
    return if (builtin.cpu.arch.isWasm()) a * b + c else @mulAdd(T, a, b, c);
}

/// Eight halves as f32. WebAssembly has no half-precision conversion, so there the bits are rearranged by hand:
/// (h & 0x7fff) << 13 is the f32 with the exponent still biased by 15, one multiplication by 2^112 fixes the bias
/// (and the subnormals); inf and nan are restored from the exponent field.
pub inline fn loadHalf(p: [*]const f16) V8 {
    if (!builtin.cpu.arch.isWasm()) return @floatCast(@as(*align(1) const @Vector(8, f16), @ptrCast(p)).*);
    const h: @Vector(8, u16) = @as(*align(1) const @Vector(8, u16), @ptrCast(p)).*;
    const w: U8x = h;
    const sh16: Sh5 = @splat(16);
    const sh13: Sh5 = @splat(13);
    const sign = (w & usplat(0x8000)) << sh16;
    const scaled: V8 = @as(V8, @bitCast((w & usplat(0x7fff)) << sh13)) * @as(V8, @bitCast(usplat(0x77800000)));
    const special = (w & usplat(0x7c00)) == usplat(0x7c00);
    const bits: U8x = @bitCast(scaled);
    return @bitCast(@select(u32, special, bits | usplat(0x7f800000), bits) | sign);
}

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
    const fx = @floor(mad(V8, x, splat(1.44269504088896341), splat(0.5)));
    x = mad(V8, -fx, splat(0.693359375), x);
    x = mad(V8, -fx, splat(-2.12194440e-4), x);
    const z = x * x;
    var y = splat(1.9875691500e-4);
    y = mad(V8, y, x, splat(1.3981999507e-3));
    y = mad(V8, y, x, splat(8.3334519073e-3));
    y = mad(V8, y, x, splat(4.1665795894e-2));
    y = mad(V8, y, x, splat(1.6666665459e-1));
    y = mad(V8, y, x, splat(5.0000001201e-1));
    y = mad(V8, y, z, x) + splat(1.0);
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
    var u = splat(0.7978845608028654) * mad(V8, splat(0.044715), x3, x);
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
    const mem = gpa.alignedAlloc(f32, .@"64", if (n == 0) 16 else n) catch unreachable;
    @memset(mem, 0);
    return mem.ptr;
}

