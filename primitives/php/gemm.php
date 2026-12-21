<?php
// Matrices are lists of rows (the nn.Linear layout): y[j] = sum_k W[j][k] * x[k].

function v0_gemv(array $W, array $x): array
{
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

/** One row of a gather table kept packed in `$table = [blob, offset, width]` (embedding-style lookup). */
function v0_gather(array $table, int $id): array
{
    [$blob, $off, $width] = $table;
    return array_values(unpack('g*', substr($blob, $off + $id * $width * 4, $width * 4)));
}
