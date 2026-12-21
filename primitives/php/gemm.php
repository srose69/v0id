<?php
// Matrices are lists of rows (the nn.Linear layout): y[j] = sum_k W[j][k] * x[k].

function v0_gemv(array $W, array $x): array
{
    if (isset($W['b'])) {                   // BLAS matrix (blas.php)
        return v0_blas_gemv($W, $x);
    }
    $n = count($x);
    $y = [];
    foreach ($W as $row) {
        $s = 0.0;
        for ($k = 0; $k < $n; ++$k) {
            $s += $row[$k] * $x[$k];
        }
        $y[] = $s;
    }
    return $y;
}

/** Rows [start, start + count) of a matrix times x (the per-head window gates). */
function v0_gemv_rows(array $W, int $start, int $count, array $x): array
{
    if (isset($W['b'])) {
        return v0_blas_gemv_rows($W, $start, $count, $x);
    }
    return v0_gemv(array_slice($W, $start, $count), $x);
}

/** One row of a gather table kept packed in `$table = [blob, offset, width]` (embedding-style lookup). */
function v0_gather(array $table, int $id): array
{
    [$blob, $off, $width] = $table;
    return array_values(unpack('g*', substr($blob, $off + $id * $width * 4, $width * 4)));
}
