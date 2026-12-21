<?php
// The process side of the PHP backend: a request loop on stdin/stdout.
// request:  4 x uint32 [n_tokens, pos0, want_logits, command (1 = quit)] then n_tokens x uint32 ids
// response: V x float32 logits if want_logits, else the 4 bytes "ok!!"

function v0_read(int $n): string
{
    $buf = '';
    while (strlen($buf) < $n) {
        $chunk = fread(STDIN, $n - strlen($buf));
        if ($chunk === false || $chunk === '') {
            exit(0);
        }
        $buf .= $chunk;
    }
    return $buf;
}

function v0_serve(callable $forward): void
{
    while (true) {
        [$T, $pos0, $want, $cmd] = array_values(unpack('V4', v0_read(16)));
        if ($cmd === 1) {
            return;
        }
        $ids = $T > 0 ? array_values(unpack('V*', v0_read(4 * $T))) : [];
        $logits = $forward($ids, $pos0, $want === 1);
        fwrite(STDOUT, $want === 1 ? $logits : 'ok!!');   // forward() returns the float32 bytes of the logits
        fflush(STDOUT);
    }
}
