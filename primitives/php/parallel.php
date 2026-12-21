<?php
// Parallelism for a single-threaded PHP: worker processes forked after the weights are loaded (so the
// weights are shared copy-on-write, not duplicated), talking to the main process through one shared-memory
// segment each. Coarse jobs only, so the ~10 us round trip is worth it: the experts of an MoE layer and
// slices of the vocabulary product. Needs ext-pcntl, ext-shmop and ext-posix; without them everything
// simply runs in the main process.

final class V0Par
{
    public static int $n = 0;
    public static array $shm = [];
    public static array $seq = [];
    public static array $pid = [];
    public const OUT = 1 << 20;        // results start 1 MiB into a segment, requests at byte 64
    public const SIZE = 2 << 20;
}

function v0_par_start(int $n): void
{
    if ($n < 1 || !function_exists('pcntl_fork') || !function_exists('shmop_open') || !function_exists('posix_getppid')) {
        return;
    }
    $parent = getmypid();
    for ($w = 0; $w < $n; ++$w) {
        $shm = shmop_open(random_int(1 << 20, PHP_INT_MAX >> 40), 'c', 0600, V0Par::SIZE);
        if ($shm === false) {
            break;
        }
        shmop_write($shm, str_repeat("\0", 64), 0);
        $pid = pcntl_fork();
        if ($pid === 0) {
            v0_par_worker($shm, $parent);
            exit(0);
        }
        V0Par::$shm[$w] = $shm;
        V0Par::$seq[$w] = 0;
        V0Par::$pid[$w] = $pid;
    }
    V0Par::$n = count(V0Par::$shm);
    register_shutdown_function('v0_par_stop');
}

/** Header: [0] request seq, [4] response seq, [8..27] kind a b n_in quit, [28] n_out. Input at 64, output at OUT. */
function v0_par_worker($shm, int $parent): void
{
    $seen = 0;
    $idle = 0;
    while (true) {
        $seq = unpack('V', shmop_read($shm, 0, 4))[1];
        if ($seq === $seen) {
            if (++$idle > 150000) {              // long idle: stop burning the core, and notice a vanished parent
                usleep(200);
                if (posix_getppid() !== $parent) {
                    return;
                }
            }
            continue;
        }
        $idle = 0;
        $seen = $seq;
        [$kind, $a, $b, $n, $quit] = array_values(unpack('V5', shmop_read($shm, 8, 20)));
        if ($quit === 1) {
            return;
        }
        $x = $n > 0 ? array_values(unpack('g*', shmop_read($shm, 64, $n * 4))) : [];
        $bytes = $kind === 1 ? pack('g*', ...v0_expert($GLOBALS['W']["l{$a}_ex"][$b], count($x), $x)) : v0_head_rows($a, $b, $x);
        shmop_write($shm, $bytes, V0Par::OUT);
        shmop_write($shm, pack('V', intdiv(strlen($bytes), 4)), 28);
        shmop_write($shm, pack('V', $seq), 4);
    }
}

function v0_par_submit(int $w, int $kind, int $a, int $b, array $x): void
{
    $shm = V0Par::$shm[$w];
    if ($x) {
        shmop_write($shm, pack('g*', ...$x), 64);
    }
    shmop_write($shm, pack('V5', $kind, $a, $b, count($x), 0), 8);
    shmop_write($shm, pack('V', ++V0Par::$seq[$w]), 0);
}

function v0_par_collect_raw(int $w): string
{
    $shm = V0Par::$shm[$w];
    $want = V0Par::$seq[$w];
    while (unpack('V', shmop_read($shm, 4, 4))[1] !== $want) {
        // spin: the worker is computing
    }
    return shmop_read($shm, V0Par::OUT, unpack('V', shmop_read($shm, 28, 4))[1] * 4);
}

function v0_par_collect(int $w): array
{
    $shm = V0Par::$shm[$w];
    $want = V0Par::$seq[$w];
    while (unpack('V', shmop_read($shm, 4, 4))[1] !== $want) {
        // spin: the worker is computing
    }
    $m = unpack('V', shmop_read($shm, 28, 4))[1];
    return array_values(unpack('g*', shmop_read($shm, V0Par::OUT, $m * 4)));
}

function v0_par_stop(): void
{
    foreach (V0Par::$shm as $w => $shm) {
        shmop_write($shm, pack('V5', 0, 0, 0, 0, 1), 8);
        shmop_write($shm, pack('V', ++V0Par::$seq[$w]), 0);
    }
    foreach (V0Par::$pid as $pid) {
        pcntl_waitpid($pid, $status);
    }
    foreach (V0Par::$shm as $shm) {
        shmop_delete($shm);
    }
    V0Par::$shm = V0Par::$pid = [];
    V0Par::$n = 0;
}

/** Vocabulary rows [a, b) of the tied head, as raw float32 bytes: embed[a..b) . y + dec_b (the bias is added inside BLAS). */
function v0_head_rows(int $a, int $b, array $y): string
{
    $W = $GLOBALS['W'];
    $n = $b - $a;
    if (isset($W['embed']['b'])) {
        $M = $W['embed'];
        FFI::memcpy(V0Blas::$x, pack('g*', ...$y), $M['c'] * 4);
        FFI::memcpy(V0Blas::$y, FFI::addr($W['dec_b_buf'][$a]), $n * 4);
        (V0Blas::$ffi->{V0Blas::$sgemv})(V0Blas::ROW_MAJOR, V0Blas::NO_TRANS, $n, $M['c'], 1.0, FFI::addr($M['b'][$a * $M['c']]), $M['c'], V0Blas::$x, 1, 1.0, V0Blas::$y, 1);
        return FFI::string(V0Blas::$y, $n * 4);
    }
    $out = v0_gemv_rows($W['embed'], $a, $n, $y);
    foreach ($out as $j => $v) {
        $out[$j] = $v + $W['dec_b'][$a + $j];
    }
    return pack('g*', ...$out);
}

/** Logits of the tied head as raw float32 bytes, the vocabulary split over the workers and the main process. */
function v0_head_logits(array $y): string
{
    $V = count($GLOBALS['W']['dec_b']);
    $parts = V0Par::$n + 1;
    if ($parts === 1) {
        return v0_head_rows(0, $V, $y);
    }
    $step = intdiv($V + $parts - 1, $parts);
    for ($w = 0; $w < V0Par::$n; ++$w) {
        v0_par_submit($w, 2, $w * $step, min($V, ($w + 1) * $step), $y);
    }
    $tail = v0_head_rows(V0Par::$n * $step, $V, $y);
    $head = '';
    for ($w = 0; $w < V0Par::$n; ++$w) {
        $head .= v0_par_collect_raw($w);
    }
    return $head . $tail;
}
