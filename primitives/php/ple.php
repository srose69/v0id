<?php
require_once __DIR__ . '/base.php';
require_once __DIR__ . '/gemm.php';
require_once __DIR__ . '/norm.php';

/** ple_in[l * PD + j] = (rmsnorm(proj * dim^-1/2) * w + lookup * sqrt(PD)) / sqrt(2), per layer l. */
function v0_ple_inputs(int $NPL, int $PD, int $D, array $proj, array $lookup, array $w, float $eps): array
{
    $dimScale = 1.0 / sqrt($D);
    $lookScale = sqrt($PD);
    $inv = 0.7071067811865476;
    $out = [];
    for ($l = 0; $l < $NPL; ++$l) {
        $ss = 0.0;
        for ($j = 0; $j < $PD; ++$j) {
            $v = $proj[$l * $PD + $j] * $dimScale;
            $ss += $v * $v;
        }
        $r = 1.0 / sqrt($ss / $PD + $eps);
        for ($j = 0; $j < $PD; ++$j) {
            $out[] = ($proj[$l * $PD + $j] * $dimScale * $r * $w[$j] + $lookup[$l * $PD + $j] * $lookScale) * $inv;
        }
    }
    return $out;
}

/** x += RMSNorm(out_proj(gelu(gate(x)) * ple)) on every stream of one state row. */
function v0_ple_read(int $S, int $D, array $x, array $gate, array $out, array $norm, array $ple, float $eps): array
{
    if (isset($gate['b'])) {                       // BLAS: all streams in one matrix product per projection
        $xs = [];
        for ($s = 0; $s < $S; ++$s) {
            $xs[] = array_slice($x, $s * $D, $D);
        }
        $g = v0_blas_gemm_rows($gate, $xs);
        foreach ($g as $s => $gs) {
            foreach ($gs as $j => $v) {
                $g[$s][$j] = 0.5 * $v * (1.0 + tanh(0.7978845608028654 * ($v + 0.044715 * $v * $v * $v))) * $ple[$j];
            }
        }
        foreach (v0_blas_gemm_rows($out, $g) as $s => $os) {
            $os = v0_rms($os, $norm, $eps);
            for ($j = 0; $j < $D; ++$j) {
                $x[$s * $D + $j] += $os[$j];
            }
        }
        return $x;
    }
    for ($s = 0; $s < $S; ++$s) {
        $xs = array_slice($x, $s * $D, $D);
        $g = v0_gemv($gate, $xs);
        foreach ($g as $j => $v) {
            $g[$j] = 0.5 * $v * (1.0 + tanh(0.7978845608028654 * ($v + 0.044715 * $v * $v * $v))) * $ple[$j];
        }
        $o = v0_rms(v0_gemv($out, $g), $norm, $eps);
        for ($j = 0; $j < $D; ++$j) {
            $x[$s * $D + $j] += $o[$j];
        }
    }
    return $x;
}
