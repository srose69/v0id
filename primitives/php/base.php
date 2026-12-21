<?php
// Scalar helpers shared by every kernel. PHP floats are doubles, so results are at least as accurate as the
// float32 backends; under opcache.jit=tracing the loops below are compiled to machine code.

function v0_sigmoid(float $x): float
{
    return 1.0 / (1.0 + exp(-$x));
}

function v0_gelu(float $x): float
{
    return 0.5 * $x * (1.0 + tanh(0.7978845608028654 * ($x + 0.044715 * $x * $x * $x)));
}

/** Little-endian float32 vector from `$n` floats at byte `$off` of `$blob`. */
function v0_load_vec(string $blob, int $off, int $n): array
{
    return array_values(unpack('g*', substr($blob, $off, $n * 4)));
}

function v0_load_mat(string $blob, int $off, int $rows, int $cols): array
{
    return array_chunk(v0_load_vec($blob, $off, $rows * $cols), $cols);
}

function v0_load_bytes(string $blob, int $off, int $n): array
{
    return array_values(unpack('C*', substr($blob, $off, $n)));
}
