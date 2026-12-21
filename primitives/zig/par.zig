//! SPMD thread pool: every thread runs the same function; big stages are split with Par.pfor and
//! ended by a spin barrier, small computations are repeated per thread (cheaper than a barrier).
const std = @import("std");
const builtin = @import("builtin");
const base = @import("base.zig");
const linux = std.os.linux;
const has_threads = builtin.os.tag == .linux and !builtin.single_threaded;
/// WebAssembly with the atomics feature: the other threads are Web Workers started by JavaScript; they sleep in
/// Atomics.wait on `gen` and call workerStep when it changes. The main thread splits a call into begin and finish so that
/// JavaScript can wake them in between.
const ext_threads = builtin.cpu.arch.isWasm() and !builtin.single_threaded; // WebAssembly (no futexes) runs on one thread

// ------------------------------------------------------------------ thread pool
const Padded = extern struct { v: std.atomic.Value(usize) align(64) };

pub const Pool = struct {
    n: usize,
    fn_ptr: ?*const fn (*anyopaque, usize) void = null,
    arg: ?*anyopaque = null,
    quit: std.atomic.Value(bool) align(64) = std.atomic.Value(bool).init(false),
    gen: std.atomic.Value(u32) align(64) = std.atomic.Value(u32).init(0),
    done: std.atomic.Value(usize) align(64) = std.atomic.Value(usize).init(0),
    arrived: std.atomic.Value(usize) align(64) = std.atomic.Value(usize).init(0),
    bgen: std.atomic.Value(usize) align(64) = std.atomic.Value(usize).init(0),
    sleepers: std.atomic.Value(u32) align(64) = std.atomic.Value(u32).init(0),
    counters: [4]Padded = .{
        .{ .v = std.atomic.Value(usize).init(0) },
        .{ .v = std.atomic.Value(usize).init(0) },
        .{ .v = std.atomic.Value(usize).init(0) },
        .{ .v = std.atomic.Value(usize).init(0) },
    },
    threads: []std.Thread = &.{},

    const spin_limit: usize = 400_000; // ~10 ms of pause-spinning before a worker sleeps

    pub fn start(self: *Pool, n: usize) void {
        self.n = if (n < 1 or !(has_threads or ext_threads)) 1 else n;
        if (has_threads and self.n > 1) {
            self.threads = base.gpa.alloc(std.Thread, self.n - 1) catch |err| @panic(@errorName(err));
            for (self.threads, 0..) |*t, i| {
                t.* = std.Thread.spawn(.{}, worker, .{ self, i + 1 }) catch |err| @panic(@errorName(err));
            }
        }
    }

    pub fn stop(self: *Pool) void {
        self.quit.store(true, .release);
        if (ext_threads) {
            self.quit.store(true, .release);
            _ = self.gen.fetchAdd(1, .release);
            return;
        }
        if (!has_threads) return;
        _ = self.gen.fetchAdd(1, .release);
        _ = linux.futex_3arg(&self.gen.raw, .{ .cmd = .WAKE, .private = true }, std.math.maxInt(i32));
        for (self.threads) |t| t.join();
    }

    fn worker(self: *Pool, tid: usize) void {
        var seen: u32 = 0;
        while (true) {
            var spins: usize = 0;
            while (self.gen.load(.acquire) == seen) {
                spins += 1;
                if (spins < spin_limit) {
                    std.atomic.spinLoopHint();
                    continue;
                }
                _ = self.sleepers.fetchAdd(1, .seq_cst);
                _ = linux.futex_4arg(&self.gen.raw, .{ .cmd = .WAIT, .private = true }, seen, null);
                _ = self.sleepers.fetchSub(1, .seq_cst);
            }
            seen = self.gen.load(.acquire);
            if (self.quit.load(.acquire)) return;
            self.fn_ptr.?(self.arg.?, tid);
            _ = self.done.fetchAdd(1, .release);
        }
    }

    /// WebAssembly threads: publish a job (the workers wake up when JavaScript notifies `gen`).
    pub fn begin(self: *Pool, f: *const fn (*anyopaque, usize) void, arg: *anyopaque) void {
        self.fn_ptr = f;
        self.arg = arg;
        self.done.store(0, .monotonic);
        for (&self.counters) |*c| c.v.store(0, .monotonic);
        _ = self.gen.fetchAdd(1, .release);
    }

    /// Runs thread 0's share of the job and waits for the workers.
    pub fn finish(self: *Pool) void {
        self.fn_ptr.?(self.arg.?, 0);
        while (self.done.load(.acquire) != self.n - 1) std.atomic.spinLoopHint();
    }

    /// Called by worker `tid` after it saw `gen` change. Returns true when the pool is shutting down.
    pub fn workerStep(self: *Pool, tid: usize) bool {
        if (self.quit.load(.acquire)) return true;
        self.fn_ptr.?(self.arg.?, tid);
        _ = self.done.fetchAdd(1, .release);
        return false;
    }

    /// Runs f(arg, tid) on every thread (the caller is thread 0) and waits for all of them.
    pub fn run(self: *Pool, f: *const fn (*anyopaque, usize) void, arg: *anyopaque) void {
        if (ext_threads and self.n > 1) {
            self.begin(f, arg);
            return self.finish();
        }
        if (!has_threads or self.n == 1) return f(arg, 0);
        self.fn_ptr = f;
        self.arg = arg;
        self.done.store(0, .monotonic);
        for (&self.counters) |*c| c.v.store(0, .monotonic);
        _ = self.gen.fetchAdd(1, .release);
        if (self.sleepers.load(.seq_cst) > 0)
            _ = linux.futex_3arg(&self.gen.raw, .{ .cmd = .WAKE, .private = true }, std.math.maxInt(i32));
        f(arg, 0);
        while (self.done.load(.acquire) != self.n - 1) std.atomic.spinLoopHint();
    }

    pub fn barrier(self: *Pool) void {
        if (self.n == 1) return;
        const g = self.bgen.load(.acquire);
        if (self.arrived.fetchAdd(1, .acq_rel) + 1 == self.n) {
            self.arrived.store(0, .monotonic);
            _ = self.bgen.fetchAdd(1, .release);
        } else {
            while (self.bgen.load(.acquire) == g) std.atomic.spinLoopHint();
        }
    }
};

/// Per-thread handle. Every thread must make the same sequence of pfor() calls.
pub const Par = struct {
    pool: *Pool,
    tid: usize,
    call: usize = 0,

    pub fn pfor(self: *Par, n: usize, grain: usize, ctx: anytype) void {
        if (n == 0) return;
        if (self.pool.n == 1) {
            var i: usize = 0;
            while (i < n) : (i += 1) ctx.run(i);
            return;
        }
        const ctr = &self.pool.counters[self.call & 3].v;
        if (self.tid == 0) self.pool.counters[(self.call + 2) & 3].v.store(0, .monotonic);
        self.call += 1;
        while (true) {
            const first = ctr.fetchAdd(grain, .monotonic);
            if (first >= n) break;
            const last = @min(first + grain, n);
            var i = first;
            while (i < last) : (i += 1) ctx.run(i);
        }
        self.pool.barrier();
    }
};

