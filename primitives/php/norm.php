<?php
require_once __DIR__ . '/base.php';
require_once __DIR__ . '/gemm.php';

function v0_rms(array $x, array $w, float $eps): array
{
    $n = count($x);
    $ss = 0.0;
    for ($i = 0; $i < $n; ++$i) {
        $ss += $x[$i] * $x[$i];
    }
    $r = 1.0 / sqrt($ss / $n + $eps);
    $y = [];
    for ($i = 0; $i < $n; ++$i) {
        $y[] = $x[$i] * $r * $w[$i];
    }
    return $y;
}

/** mHC maps of one state row (S streams of D): [pre[S], post[S], res[S*S] indexed in * S + out]. */
function v0_mhc_maps(int $S, int $iters, array $W, array $alpha, array $bias, array $x, float $eps): array
{
    $n = count($x);
    $ss = 0.0;
    for ($i = 0; $i < $n; ++$i) {
        $ss += $x[$i] * $x[$i];
    }
    $r = 1.0 / sqrt($ss / $n + $eps);
    $d = v0_gemv($W, $x);                     // W (x r) = r (W x): scale the 24 outputs, not the 1024 inputs
    foreach ($d as $i => $v) {
        $d[$i] = $v * $r;
    }
    $pre = [];
    $post = [];
    for ($s = 0; $s < $S; ++$s) {
        $pre[] = v0_sigmoid($alpha[0] * $d[$s] + $bias[$s]);
        $post[] = 2.0 * v0_sigmoid($alpha[1] * $d[$S + $s] + $bias[$S + $s]);
    }
    $seps = 1e-6;
    $a = [];
    for ($i = 0; $i < $S; ++$i) {
        $top = -1e30;
        for ($j = 0; $j < $S; ++$j) {
            $a[$i * $S + $j] = $alpha[2] * $d[2 * $S + $i * $S + $j] + $bias[2 * $S + $i * $S + $j];
            $top = max($top, $a[$i * $S + $j]);
        }
        $tot = 0.0;
        for ($j = 0; $j < $S; ++$j) {
            $a[$i * $S + $j] = exp($a[$i * $S + $j] - $top);
            $tot += $a[$i * $S + $j];
        }
        for ($j = 0; $j < $S; ++$j) {
            $a[$i * $S + $j] = $a[$i * $S + $j] / $tot + $seps;
        }
    }
    for ($it = 0; $it < $iters; ++$it) {
        if ($it > 0) {
            for ($i = 0; $i < $S; ++$i) {
                $tot = 0.0;
                for ($j = 0; $j < $S; ++$j) {
                    $tot += $a[$i * $S + $j];
                }
                for ($j = 0; $j < $S; ++$j) {
                    $a[$i * $S + $j] /= $tot + $seps;
                }
            }
        }
        for ($j = 0; $j < $S; ++$j) {
            $tot = 0.0;
            for ($i = 0; $i < $S; ++$i) {
                $tot += $a[$i * $S + $j];
            }
            for ($i = 0; $i < $S; ++$i) {
                $a[$i * $S + $j] /= $tot + $seps;
            }
        }
    }
    return [$pre, $post, $a];
}

function v0_mhc_mix(int $S, int $D, array $pre, array $x): array
{
    $y = array_fill(0, $D, 0.0);
    for ($s = 0; $s < $S; ++$s) {
        $p = $pre[$s];
        for ($j = 0; $j < $D; ++$j) {
            $y[$j] += $p * $x[$s * $D + $j];
        }
    }
    return $y;
}

/** out[o] = sum_i res[i][o] x[i] + post[o] branch */
function v0_mhc_merge(int $S, int $D, array $x, array $res, array $post, array $branch): array
{
    $y = [];
    for ($o = 0; $o < $S; ++$o) {
        for ($j = 0; $j < $D; ++$j) {
            $acc = $post[$o] * $branch[$j];
            for ($i = 0; $i < $S; ++$i) {
                $acc += $res[$i * $S + $o] * $x[$i * $D + $j];
            }
            $y[] = $acc;
        }
    }
    return $y;
}

function v0_plain_merge(array $x, array $branch): array
{
    $n = count($x);
    for ($i = 0; $i < $n; ++$i) {
        $x[$i] += $branch[$i];
    }
    return $x;
}

/** GTrXL output gate: x + sigmoid(W x + b) * branch */
function v0_gate_merge(array $gateW, array $gateB, array $x, array $branch): array
{
    $g = v0_gemv($gateW, $x);
    $n = count($x);
    for ($i = 0; $i < $n; ++$i) {
        $x[$i] += v0_sigmoid($g[$i] + $gateB[$i]) * $branch[$i];
    }
    return $x;
}
