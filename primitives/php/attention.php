<?php
require_once __DIR__ . '/base.php';

/** Interleaved RoPE of every head of `$v` (heads * hd) at position `$pos`; cos/sin are flat [pos][hd/2]. */
function v0_rope(array $v, int $heads, int $hd, array $cos, array $sin, int $pos): array
{
    $h2 = intdiv($hd, 2);
    for ($h = 0; $h < $heads; ++$h) {
        for ($i = 0; $i < $h2; ++$i) {
            $a = $v[$h * $hd + 2 * $i];
            $b = $v[$h * $hd + 2 * $i + 1];
            $c = $cos[$pos * $h2 + $i];
            $s = $sin[$pos * $h2 + $i];
            $v[$h * $hd + 2 * $i] = $a * $c - $b * $s;
            $v[$h * $hd + 2 * $i + 1] = $a * $s + $b * $c;
        }
    }
    return $v;
}

/** Softmax attention of one query head over cache slots [start, end); zero when no key is visible. */
function v0_attend($q, $kc, $vc, int $start, int $end, int $hd): array
{
    if ($kc instanceof FFI\CData) {          // cache in FFI buffers: BLAS path
        return v0_attend_blas($q, $kc, $vc, $start, $end, $hd);
    }
    $out = array_fill(0, $hd, 0.0);
    $n = $end - $start;
    if ($n <= 0) {
        return $out;
    }
    $sc = [];
    $top = -1e30;
    for ($p = 0; $p < $n; ++$p) {
        $k = $kc[$start + $p];
        $s = 0.0;
        for ($d = 0; $d < $hd; ++$d) {
            $s += $q[$d] * $k[$d];
        }
        $sc[$p] = $s;
        if ($s > $top) {
            $top = $s;
        }
    }
    $sum = 0.0;
    for ($p = 0; $p < $n; ++$p) {
        $sc[$p] = exp($sc[$p] - $top);
        $sum += $sc[$p];
    }
    for ($p = 0; $p < $n; ++$p) {
        $w = $sc[$p] / $sum;
        $v = $vc[$start + $p];
        for ($d = 0; $d < $hd; ++$d) {
            $out[$d] += $w * $v[$d];
        }
    }
    return $out;
}

/** Cache slot range [start, end) a query at `$qpos` reads for one window; keys sit at p % kev == koff in slot (p - koff) / kev. */
function v0_slot_range(int $qpos, int $window, int $kev, int $koff): array
{
    $ke = $qpos >= $koff ? intdiv($qpos - $koff, $kev) + 1 : 0;
    $low = $qpos + 1 > $window ? $qpos + 1 - $window : 0;
    $ks = $low <= $koff ? 0 : intdiv($low - $koff + $kev - 1, $kev);
    return [$ks, max($ks, $ke)];
}

/** Selected rows of a call: positions p = pos0 + t with p % every == offset. */
function v0_select(int $T, int $pos0, int $every, int $offset): array
{
    $rows = [];
    for ($t = 0; $t < $T; ++$t) {
        if (($pos0 + $t) % $every === $offset) {
            $rows[] = $t;
        }
    }
    return $rows;
}
