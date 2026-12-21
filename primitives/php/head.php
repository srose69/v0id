<?php
require_once __DIR__ . '/base.php';
require_once __DIR__ . '/gemm.php';
require_once __DIR__ . '/norm.php';

/** Last row: mHC read-out (or the single stream), final RMSNorm, dense, GELU, LayerNorm -> y[E]. */
function v0_head_vector(int $S, int $D, bool $mhc, ?array $hcW, ?array $hcA, ?array $hcB, array $finalNorm, array $dense, array $denseB, array $lnW, array $lnB, float $eps, array $x): array
{
    if ($mhc) {
        $ss = 0.0;
        foreach ($x as $v) {
            $ss += $v * $v;
        }
        $r = 1.0 / sqrt($ss / count($x) + $eps);
        $nx = [];
        foreach ($x as $v) {
            $nx[] = $v * $r;
        }
        $lg = v0_gemv($hcW, $nx);
        $h = array_fill(0, $D, 0.0);
        for ($s = 0; $s < $S; ++$s) {
            $g = v0_sigmoid($hcA[0] * $lg[$s] + $hcB[$s]);
            for ($j = 0; $j < $D; ++$j) {
                $h[$j] += $g * $x[$s * $D + $j];
            }
        }
    } else {
        $h = $x;
    }
    $y = v0_gemv($dense, v0_rms($h, $finalNorm, $eps));
    $E = count($y);
    $mean = 0.0;
    foreach ($y as $j => $v) {
        $y[$j] = v0_gelu($v + $denseB[$j]);
        $mean += $y[$j];
    }
    $mean /= $E;
    $var = 0.0;
    foreach ($y as $v) {
        $var += ($v - $mean) * ($v - $mean);
    }
    $inv = 1.0 / sqrt($var / $E + $eps);
    foreach ($y as $j => $v) {
        $y[$j] = ($v - $mean) * $inv * $lnW[$j] + $lnB[$j];
    }
    return $y;
}
