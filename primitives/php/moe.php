<?php
require_once __DIR__ . '/base.php';
require_once __DIR__ . '/gemm.php';

/**
 * Hidden rows of one SwiMGLU: t[j] = sum_m silu(g_m) (full - g_m), full = W x, g_m = (W * M_m) x.
 * `$bits` is the flat byte list [row][mask][K/8]; bit k % 8 of byte k / 8 is the mask of weight k.
 */
function v0_swimglu_hidden(array $W, array $bits, int $K, array $x): array
{
    $kb = $K >> 3;
    $t = [];
    foreach ($W as $j => $row) {
        $full = 0.0;
        $g0 = $g1 = $g2 = $g3 = 0.0;
        $base = $j * 4 * $kb;
        for ($c = 0; $c < $kb; ++$c) {
            $b0 = $bits[$base + $c];
            $b1 = $bits[$base + $kb + $c];
            $b2 = $bits[$base + 2 * $kb + $c];
            $b3 = $bits[$base + 3 * $kb + $c];
            for ($i = 0; $i < 8; ++$i) {
                $k = ($c << 3) + $i;
                $p = $row[$k] * $x[$k];
                $full += $p;
                if (($b0 >> $i) & 1) {
                    $g0 += $p;
                }
                if (($b1 >> $i) & 1) {
                    $g1 += $p;
                }
                if (($b2 >> $i) & 1) {
                    $g2 += $p;
                }
                if (($b3 >> $i) & 1) {
                    $g3 += $p;
                }
            }
        }
        $t[$j] = $g0 / (1.0 + exp(-$g0)) * ($full - $g0) + $g1 / (1.0 + exp(-$g1)) * ($full - $g1)
            + $g2 / (1.0 + exp(-$g2)) * ($full - $g2) + $g3 / (1.0 + exp(-$g3)) * ($full - $g3);
    }
    return $t;
}

/** One expert: [W, down, bits], or with BLAS [fused, down, hidden]: fused = [W; W*M0; ..; W*M3], one product gives full and the four gates. */
function v0_expert(array $ex, int $K, array $x): array
{
    if (is_int($ex[2])) {
        $H = $ex[2];
        $y = v0_gemv($ex[0], $x);
        $t = [];
        for ($j = 0; $j < $H; ++$j) {
            $full = $y[$j];
            $g0 = $y[$H + $j];
            $g1 = $y[2 * $H + $j];
            $g2 = $y[3 * $H + $j];
            $g3 = $y[4 * $H + $j];
            $t[$j] = $g0 / (1.0 + exp(-$g0)) * ($full - $g0) + $g1 / (1.0 + exp(-$g1)) * ($full - $g1)
                + $g2 / (1.0 + exp(-$g2)) * ($full - $g2) + $g3 / (1.0 + exp(-$g3)) * ($full - $g3);
        }
        return v0_gemv($ex[1], $t);
    }
    return v0_gemv($ex[1], v0_swimglu_hidden($ex[0], $ex[2], $K, $x));
}

/**
 * FFN of one token. `$routed` are the routed experts (empty for a dense FFN), `$shared` the always-on expert (or the
 * single dense one). Routing: sigmoid affinities, top-k of affinity + bias, weights = affinities renormalized over the
 * selected experts. With worker processes (parallel.php) the selected experts of layer `$layer` run concurrently.
 */
function v0_ffn(int $K, array $x, array $routed, ?array $router, ?array $bias, int $topk, ?array $shared, int $layer = -1): array
{
    $out = array_fill(0, $K, 0.0);
    $jobs = [];                                   // [expert index in the layer's list, weight]
    if ($routed) {
        $s = array_map('v0_sigmoid', v0_gemv($router, $x));
        $pick = [];
        foreach ($s as $e => $v) {
            $pick[$e] = $v + $bias[$e];
        }
        $order = array_keys($pick);
        usort($order, function ($a, $b) use ($pick) {
            return ($pick[$b] <=> $pick[$a]) ?: ($a <=> $b);   // highest first, lowest index on ties
        });
        $chosen = array_slice($order, 0, $topk);
        $total = 0.0;
        foreach ($chosen as $e) {
            $total += $s[$e];
        }
        $total = max($total, 1e-9);
        foreach ($chosen as $e) {
            $jobs[] = [$e, $s[$e] / $total];
        }
    }
    if ($shared !== null) {
        $jobs[] = [count($routed), 1.0];
    }
    $experts = array_merge($routed, $shared !== null ? [$shared] : []);
    $remote = ($layer >= 0 && V0Par::$n > 0) ? min(V0Par::$n, count($jobs) - 1) : 0;
    for ($k = 0; $k < $remote; ++$k) {
        v0_par_submit($k, 1, $layer, $jobs[$k][0], $x);
    }
    for ($k = $remote; $k < count($jobs); ++$k) {
        foreach (v0_expert($experts[$jobs[$k][0]], $K, $x) as $d => $v) {
            $out[$d] += $jobs[$k][1] * $v;
        }
    }
    for ($k = 0; $k < $remote; ++$k) {
        foreach (v0_par_collect($k) as $d => $v) {
            $out[$d] += $jobs[$k][1] * $v;
        }
    }
    return $out;
}
