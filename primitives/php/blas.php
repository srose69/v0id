<?php
// Hot matrix-vector products inside the PHP process, through FFI to a CBLAS library (OpenBLAS if present,
// otherwise the system libblas). Weights live in FFI float32 buffers (4 bytes each, no PHP zvals); the
// activations stay PHP arrays and are moved with pack/unpack (~0.5 us and ~4 us per 256 floats).
// A matrix is ['b' => float*, 'r' => rows, 'c' => cols]; v0_gemv() accepts it next to plain row lists.

final class V0Blas
{
    public static ?FFI $ffi = null;
    public static $x;      // scratch float buffers
    public static $y;
    public static string $lib = '';
    public static string $sgemv = 'cblas_sgemv';
    public static string $sgemm = 'cblas_sgemm';
    public const ROW_MAJOR = 101;
    public const NO_TRANS = 111;
    public const TRANS = 112;
    public const SCRATCH = 1 << 17;
}

/** Binds cblas_sgemv from the first usable library. Returns false (pure-PHP kernels) if FFI or BLAS is missing. */
function v0_blas_init(): bool
{
    if (V0Blas::$ffi !== null) {
        return true;
    }
    if (!extension_loaded('FFI') || getenv('V0ID_PHP_BLAS') === '0') {
        return false;
    }
    $candidates = array_filter([getenv('V0ID_BLAS') ?: null, 'libopenblas.so.0', 'libblas.so.3', 'libgslcblas.so.0']);
    foreach ($candidates as $lib) {
        foreach (['cblas_sgemv', 'scipy_cblas_sgemv'] as $symbol) {   // OpenBLAS builds may prefix their symbols
            try {
                $gemm = str_replace('sgemv', 'sgemm', $symbol);
                V0Blas::$ffi = FFI::cdef("void $symbol(int order, int trans, int m, int n, float alpha, const float* a, int lda, const float* x, int incx, float beta, float* y, int incy);
                    void $gemm(int order, int ta, int tb, int m, int n, int k, float alpha, const float* a, int lda, const float* b, int ldb, float beta, float* c, int ldc);", $lib);
                V0Blas::$sgemv = $symbol;
                V0Blas::$sgemm = $gemm;
                V0Blas::$x = FFI::new('float[' . V0Blas::SCRATCH . ']');
                V0Blas::$y = FFI::new('float[' . V0Blas::SCRATCH . ']');
                V0Blas::$lib = $lib;
                return true;
            } catch (Throwable $e) {
                V0Blas::$ffi = null;
            }
        }
    }
    return false;
}

function v0_blas_mat(string $blob, int $off, int $rows, int $cols): array
{
    $buf = FFI::new('float[' . ($rows * $cols) . ']', false);
    FFI::memcpy($buf, substr($blob, $off, $rows * $cols * 4), $rows * $cols * 4);
    return ['b' => $buf, 'r' => $rows, 'c' => $cols];
}

function v0_blas_vec(string $blob, int $off, int $n)
{
    $buf = FFI::new('float[' . $n . ']', false);
    FFI::memcpy($buf, substr($blob, $off, $n * 4), $n * 4);
    return $buf;
}

/** Matrices with equal column counts stacked row-wise into one (q, k, v in a single product). */
function v0_blas_cat(array $mats): array
{
    $rows = 0;
    foreach ($mats as $m) {
        $rows += $m['r'];
    }
    $cols = $mats[0]['c'];
    $buf = FFI::new('float[' . ($rows * $cols) . ']', false);
    $at = 0;
    foreach ($mats as $m) {
        FFI::memcpy(FFI::addr($buf[$at]), $m['b'], $m['r'] * $cols * 4);
        $at += $m['r'] * $cols;
    }
    return ['b' => $buf, 'r' => $rows, 'c' => $cols];
}

function v0_blas_gemv(array $M, array $x): array
{
    FFI::memcpy(V0Blas::$x, pack('g*', ...$x), $M['c'] * 4);
    (V0Blas::$ffi->{V0Blas::$sgemv})(V0Blas::ROW_MAJOR, V0Blas::NO_TRANS, $M['r'], $M['c'], 1.0, $M['b'], $M['c'], V0Blas::$x, 1, 0.0, V0Blas::$y, 1);
    return array_values(unpack('g*', FFI::string(V0Blas::$y, $M['r'] * 4)));
}

/** S vectors (rows of C = xs * M^T) through one sgemm: the streams of a state row share a single call. */
function v0_blas_gemm_rows(array $M, array $xs): array
{
    $S = count($xs);
    FFI::memcpy(V0Blas::$x, pack('g*', ...array_merge(...$xs)), $S * $M['c'] * 4);
    (V0Blas::$ffi->{V0Blas::$sgemm})(V0Blas::ROW_MAJOR, V0Blas::NO_TRANS, V0Blas::TRANS, $S, $M['r'], $M['c'], 1.0, V0Blas::$x, $M['c'], $M['b'], $M['c'], 0.0, V0Blas::$y, $M['r']);
    return array_chunk(array_values(unpack('g*', FFI::string(V0Blas::$y, $S * $M['r'] * 4))), $M['r']);
}

function v0_blas_gemv_rows(array $M, int $start, int $count, array $x): array
{
    FFI::memcpy(V0Blas::$x, pack('g*', ...$x), $M['c'] * 4);
    (V0Blas::$ffi->{V0Blas::$sgemv})(V0Blas::ROW_MAJOR, V0Blas::NO_TRANS, $count, $M['c'], 1.0, FFI::addr($M['b'][$start * $M['c']]), $M['c'], V0Blas::$x, 1, 0.0, V0Blas::$y, 1);
    return array_values(unpack('g*', FFI::string(V0Blas::$y, $count * 4)));
}

/** Attention of one query over cache slots [start, end) kept in FFI buffers (kb, vb: [slots][hd]). */
function v0_attend_blas(array $q, $kb, $vb, int $start, int $end, int $hd): array
{
    $n = $end - $start;
    if ($n <= 0) {
        return array_fill(0, $hd, 0.0);
    }
    $ffi = V0Blas::$ffi;
    FFI::memcpy(V0Blas::$x, pack('g*', ...$q), $hd * 4);
    ($ffi->{V0Blas::$sgemv})(V0Blas::ROW_MAJOR, V0Blas::NO_TRANS, $n, $hd, 1.0, FFI::addr($kb[$start * $hd]), $hd, V0Blas::$x, 1, 0.0, V0Blas::$y, 1);
    $sc = array_values(unpack('g*', FFI::string(V0Blas::$y, $n * 4)));
    $top = max($sc);
    $sum = 0.0;
    foreach ($sc as $p => $s) {
        $sc[$p] = exp($s - $top);
        $sum += $sc[$p];
    }
    foreach ($sc as $p => $s) {
        $sc[$p] = $s / $sum;
    }
    FFI::memcpy(V0Blas::$x, pack('g*', ...$sc), $n * 4);
    ($ffi->{V0Blas::$sgemv})(V0Blas::ROW_MAJOR, V0Blas::TRANS, $n, $hd, 1.0, FFI::addr($vb[$start * $hd]), $hd, V0Blas::$x, 1, 0.0, V0Blas::$y, 1);
    return array_values(unpack('g*', FFI::string(V0Blas::$y, $hd * 4)));
}

function v0_blas_store(array $row, $buf, int $slot, int $hd): void
{
    FFI::memcpy(FFI::addr($buf[$slot * $hd]), pack('g*', ...$row), $hd * 4);
}
