<?php
// Entry point of the PHP primitives: base (math, loaders) gemm norm attention moe ple head server.
require_once __DIR__ . '/base.php';
require_once __DIR__ . '/blas.php';
require_once __DIR__ . '/gemm.php';
require_once __DIR__ . '/norm.php';
require_once __DIR__ . '/attention.php';
require_once __DIR__ . '/moe.php';
require_once __DIR__ . '/ple.php';
require_once __DIR__ . '/head.php';
require_once __DIR__ . '/parallel.php';
require_once __DIR__ . '/server.php';
