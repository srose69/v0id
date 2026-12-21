"""PHP backend: generates one model.php per config (constants and layer structure written out, weights loaded
from a dense float32 blob) on top of primitives/php, and runs it as a long-lived `php` process that serves
forward calls over stdin/stdout. Pure PHP, no extension needed; run with opcache.jit=tracing it compiles the
kernel loops to machine code. Weights are decoded to float32 at load time (no packed formats), and it is
orders of magnitude slower than the native backends: it exists so that PHP programs can run v0id models
with kernels they can read, and as a third example of a backend in a scripting language.
"""
import os
import re
import shutil
import struct
import subprocess

import numpy as np

from . import ROOT
from .build import build_lock, digest, kernel_dir, private_path, read_tree, write_atomic
from .cpp import Gen
from .layout import Layout
from .session import Session

PRIMITIVES = os.path.join(ROOT, 'primitives', 'php')


def php_command():
    for candidate in (os.environ.get('V0ID_PHP'), 'php8.3', 'php8.4', 'php8.2', 'php'):
        if candidate and shutil.which(candidate):
            return shutil.which(candidate)
    raise RuntimeError('php not found (apt install php-cli, or set V0ID_PHP)')


def fnum(x):
    return repr(float(x))


class PhpGen(Gen):
    def __init__(self, cfg, layout, blas=False):
        super().__init__(cfg, layout)
        self.blas = blas

    def emit_loaders(self):
        c, e, w = self.c, self.e, self.w
        D = self.D
        mat = 'v0_blas_mat' if self.blas else 'v0_load_mat'
        w('function v0_load_weights(string $blob): array')
        w('{')
        w('    $W = [];')
        for key, val in e.items():
            kind = key[-1] if re.fullmatch(r'l\d+_x\d+[wdbf]', key) else None   # expert matrix: w plain, d down, b bits, f fused
            if val['t'] == 'vec':
                w(f"    $W['{key}'] = v0_load_vec($blob, {val['off']}, {val['n']});")
                if key == 'dec_b' and self.blas:
                    w(f"    $W['dec_b_buf'] = v0_blas_vec($blob, {val['off']}, {val['n']});   // the head's bias is added inside BLAS")
            elif val['t'] == 'mat':
                if (kind == 'f' and not self.blas) or (kind == 'w' and self.blas):
                    continue                      # the plain or the fused expert matrix, whichever this mode does not use
                if key == 'ple_table':
                    w(f"    $W['{key}'] = [$blob, {val['off']}, {val['cols']}];   // gathered row by row, never expanded")
                    continue
                if key == 'embed':
                    w(f"    $W['embed_raw'] = [$blob, {val['off']}, {val['cols']}];   // token lookup")
                w(f"    $W['{key}'] = {mat}($blob, {val['off']}, {val['rows']}, {val['cols']});")
            elif not self.blas:
                layer = int(key[1:key.index('_')])
                hidden = c.layers[layer].ffn.hidden
                w(f"    $W['{key}'] = v0_load_bytes($blob, {val['off']}, {hidden * 4 * (D // 8)});")
        for i, layer in enumerate(c.layers):
            if layer.attn and layer.attn.kv_from is None:       # q, k, v in one matrix: one product per row
                w(f"    $W['l{i}_wqkv'] = v0_cat([$W['l{i}_wq'], $W['l{i}_wk'], $W['l{i}_wv']]);")
                w(f"    unset($W['l{i}_wq'], $W['l{i}_wk'], $W['l{i}_wv']);")
        for i in range(len(c.layers)):
            f, n_exp, shared, ne, topk = self.ffn_info(i)
            h = c.layers[i].ffn.hidden
            if self.blas:
                parts = ', '.join(f"[$W['l{i}_x{x}f'], $W['l{i}_x{x}d'], {h}]" for x in range(ne))
            else:
                parts = ', '.join(f"[$W['l{i}_x{x}w'], $W['l{i}_x{x}d'], $W['l{i}_x{x}b']]" for x in range(ne))
            w(f"    $W['l{i}_ex'] = [{parts}];")
        w('    return $W;')
        w('}')
        w('')

    # ------------------------------------------------------------ one layer
    def residual_in(self, tag, norm, row):
        """PHP statements computing $h (normed layer input) of $x[row] and, for mHC, its maps."""
        w, S, D = self.w, self.S, self.D
        if self.mhc:
            it = self.c.residual.sinkhorn_iters
            w(f"[$pre, $post, $res] = v0_mhc_maps({S}, {it}, $W['{tag}_w'], $W['{tag}_a'], $W['{tag}_b'], $x[{row}], EPS);")
            w(f"$h = v0_rms(v0_mhc_mix({S}, {D}, $pre, $x[{row}]), $W['{norm}'], EPS);")
        else:
            w(f"$h = v0_rms($x[{row}], $W['{norm}'], EPS);")

    def residual_out(self, tag, row, branch):
        w, S, D = self.w, self.S, self.D
        if self.mhc:
            w(f'$x[{row}] = v0_mhc_merge({S}, {D}, $x[{row}], $res, $post, {branch});')
        elif self.c.residual.type == 'gate':
            w(f"$x[{row}] = v0_gate_merge($W['{tag}_w'], $W['{tag}_b'], $x[{row}], {branch});")
        else:
            w(f'$x[{row}] = v0_plain_merge($x[{row}], {branch});')

    def attention_sublayer(self, i, layer, rows):
        a, w, D = layer.attn, self.w, self.D
        f = f'l{i}'
        H, KVH, HD = a.heads, a.kv_heads, a.head_dim
        o, kev, koff, caps = self.kv_source(i)
        owns = a.kv_from is None
        w(f'if (count({rows}) > 0) {{')
        w('    $hs = []; $qs = []; $mp = [];')
        w(f'    foreach ({rows} as $r) {{')
        self.residual_in(f'{f}_ra', f'{f}_an', '$r')
        w('        $hs[$r] = $h;')
        if self.mhc:
            w('        $mp[$r] = [$post, $res];')
        if owns:
            w(f"        $qkv = v0_gemv($W['{f}_wqkv'], $h);   // q | k | v from one product")
            w(f'        $qs[$r] = array_slice($qkv, 0, {H * HD});')
            w(f'        $k = v0_rope(array_slice($qkv, {H * HD}, {KVH * HD}), {KVH}, {HD}, $COS, $SIN, $pos0 + $r);')
            w(f'        $v = array_slice($qkv, {H * HD + KVH * HD}, {KVH * HD});')
            w(f'        $slot = intdiv($pos0 + $r - {koff}, {kev});')
            w(f'        for ($g = 0; $g < {KVH}; ++$g) {{')
            if self.blas:
                w(f"            v0_blas_store(array_slice($k, $g * {HD}, {HD}), $KC[{o}][$g], $slot, {HD});")
                w(f"            v0_blas_store(array_slice($v, $g * {HD}, {HD}), $VC[{o}][$g], $slot, {HD});")
            else:
                w(f"            $KC[{o}][$g][$slot] = array_slice($k, $g * {HD}, {HD});")
                w(f"            $VC[{o}][$g][$slot] = array_slice($v, $g * {HD}, {HD});")
            w('        }')
        else:
            w(f"        $qs[$r] = v0_gemv($W['{f}_wq'], $h);")
        w('    }')
        w(f'    foreach ({rows} as $r) {{')
        if self.mhc:
            w('        [$post, $res] = $mp[$r];')
        w(f"        $q = v0_rope($qs[$r], {H}, {HD}, $COS, $SIN, $pos0 + $r);")
        w(f'        $qpos = $pos0 + $r;')
        w(f'        $att = [];')
        w(f'        for ($hh = 0; $hh < {H}; ++$hh) {{')
        w(f'            $g = intdiv($hh, {H // KVH});')
        w(f'            $qv = array_slice($q, $hh * {HD}, {HD});')
        w(f'            foreach ($qv as $d => $val) {{ $qv[$d] = $val * {fnum(1.0 / HD ** 0.5)}; }}')
        w(f'            $ow = [];')
        w(f'            foreach ([{", ".join(map(str, a.windows))}] as $win) {{')
        w(f'                [$ks, $ke] = v0_slot_range($qpos, $win, {kev}, {koff});')
        w(f"                $ow[] = v0_attend($qv, $KC[{o}][$g], $VC[{o}][$g], $ks, $ke, {HD});")
        w('            }')
        if len(a.windows) == 1:
            w('            $mix = $ow[0];')
        else:
            nw = len(a.windows)
            w(f"            $gl = v0_gemv_rows($W['{f}_gw'], $hh * {nw}, {nw}, $hs[$r]);")
            w(f"            foreach ($gl as $wi => $val) {{ $gl[$wi] = $val + $W['{f}_gb'][$hh * {nw} + $wi]; }}")
            w('            $top = max($gl); $sum = 0.0;')
            w('            foreach ($gl as $wi => $val) { $gl[$wi] = exp($val - $top); $sum += $gl[$wi]; }')
            w(f'            $mix = array_fill(0, {HD}, 0.0);')
            w(f'            foreach ($gl as $wi => $val) {{ for ($d = 0; $d < {HD}; ++$d) {{ $mix[$d] += $val / $sum * $ow[$wi][$d]; }} }}')
        w('            foreach ($mix as $val) { $att[] = $val; }')
        w('        }')
        w(f"        $branch = v0_gemv($W['{f}_wo'], $att);")
        self.residual_out(f'{f}_ra', '$r', '$branch')
        w('    }')
        w('}')

    def ffn_sublayer(self, i, layer, rows, loops=1):
        w = self.w
        f = f'l{i}'
        fcfg, n_exp, shared, ne, topk = self.ffn_info(i)
        D = self.D
        routed = f"array_slice($W['{f}_ex'], 0, {n_exp})" if n_exp else '[]'
        shared_ex = f"$W['{f}_ex'][{n_exp}]" if (shared or not n_exp) else 'null'
        router = f"$W['{f}_router']" if n_exp else 'null'
        bias = f"$W['{f}_rbias']" if n_exp else 'null'
        w(f'for ($loop = 0; $loop < {loops}; ++$loop) {{')
        w(f'    foreach ({rows} as $r) {{')
        self.residual_in(f'{f}_rf', f'{f}_fn', '$r')
        w(f'        $branch = v0_ffn({D}, $h, {routed}, {router}, {bias}, {topk}, {shared_ex}, {i});')
        self.residual_out(f'{f}_rf', '$r', '$branch')
        if i in self.ple_slot:
            slot = self.ple_slot[i]
            pd = self.c.ple_dim
            w(f"        $x[$r] = v0_ple_read({self.S}, {D}, $x[$r], $W['{f}_pg'], $W['{f}_po'], $W['{f}_pn'], array_slice($ple[$r], {slot * pd}, {pd}), EPS);")
        w('    }')
        w('}')

    def emit_layer(self, i, layer, last_owner):
        w, mode = self.w, self.mode[i]
        ev, off = self.every[i], self.offset[i]
        w(f'    // ---- layer {i}: {layer.type}' + (f', keep every {ev} offset {off} ({mode})' if mode else ''))
        w('    {')
        if mode:
            w(f'        $sel = v0_select($T, $pos0, {ev}, {off});')
        else:
            w('        $sel = $all;')
        self.lines.append('')
        base = len(self.lines)
        if layer.type == 'block':
            self.attention_sublayer(i, layer, '$sel')
            self.ffn_sublayer(i, layer, '$sel' if mode == 'skip' else '$all')
        else:
            self.ffn_sublayer(i, layer, '$sel', layer.loops)
        for k in range(base, len(self.lines)):
            self.lines[k] = '        ' + self.lines[k] if self.lines[k] else ''
        w('    }')

    # ------------------------------------------------------------ whole file
    def generate(self):
        c, e = self.c, self.e
        w, S, D = self.w, self.S, self.D
        self.tags = set()
        n_ple, pd = len(self.ple), c.ple_dim or 16
        w('<?php')
        w('// Generated by dynamik/php.py. Do not edit; delete to rebuild.')
        w("require_once '" + os.path.join(PRIMITIVES, 'v0id.php') + "';")
        if self.blas:
            w("if (!v0_blas_init()) { fwrite(STDERR, \"BLAS through FFI is unavailable; set V0ID_PHP_BLAS=0 for the pure-PHP kernels\\n\"); exit(2); }")
        w('')
        w(f'const EPS = {fnum(c.norm_eps)};')
        w('')
        self.emit_loaders()
        w('$W = v0_load_weights(file_get_contents($argv[1]));')
        w('$KC = []; $VC = [];')
        for j, layer_index in enumerate(self.owners):
            a = self.c.layers[layer_index].attn
            if self.blas:
                slots = self.c.context_len // self.every[layer_index] + 1
                heads = ', '.join(f"FFI::new('float[{slots * a.head_dim}]', false)" for _ in range(a.kv_heads))
                w(f'$KC[{j}] = [{heads}]; $VC[{j}] = [{heads.replace("FFI::new", "FFI::new")}];')
            else:
                w(f'$KC[{j}] = array_fill(0, {a.kv_heads}, []); $VC[{j}] = $KC[{j}];')
        if c.max_window:
            w(f"$COS = $W['cos']; $SIN = $W['sin'];")
        else:
            w('$COS = []; $SIN = [];')
        w('')
        w('function forward(array $ids, int $pos0, bool $want): string')
        w('{')
        w('    global $W, $KC, $VC, $COS, $SIN;')
        w('    $T = count($ids);')
        w('    $x = []; $ple = [];')
        w('    for ($t = 0; $t < $T; ++$t) {')
        w(f"        $orig = v0_gemv($W['embproj'], v0_gather($W['embed_raw'], $ids[$t]));")
        w(f'        $x[$t] = [];')
        w(f'        for ($s = 0; $s < {S}; ++$s) {{ foreach ($orig as $val) {{ $x[$t][] = $val; }} }}')
        if self.ple:
            w(f"        $ple[$t] = v0_ple_inputs({n_ple}, {pd}, {D}, v0_gemv($W['ple_proj'], $orig), v0_gather($W['ple_table'], $ids[$t]), $W['ple_norm'], EPS);")
        w('    }')
        w('    $all = range(0, $T - 1);')
        last_owner = self.owners[-1] if self.owners else -1
        for i, layer in enumerate(c.layers):
            self.emit_layer(i, layer, last_owner)
        w('    if (!$want) {')
        w("        return '';")
        w('    }')
        hc = ("$W['hc_w'], $W['hc_a'], $W['hc_b']" if self.mhc else 'null, null, null')
        w(f"    $y = v0_head_vector({S}, {D}, {'true' if self.mhc else 'false'}, {hc}, $W['final_norm'], $W['dense'], $W['dense_b'], $W['ln_w'], $W['ln_b'], EPS, $x[$T - 1]);")
        w('    $logits = v0_head_logits($y);')
        w('    return $logits;')
        w('}')
        w('')
        w('v0_par_start((int) ($argv[2] ?? 0));          // worker processes share the weights copy-on-write')
        w('v0_serve(\'forward\');')
        return '\n'.join(self.lines) + '\n'


class PhpSession(Session):
    abi = 'php'

    def __init__(self, cfg, layout, script, blob_path, command, workers=0):
        super().__init__()
        self.capacity, self.chunk, self.vocab = cfg.context_len, 128, cfg.vocab_size
        self.layout, self.script = layout, script
        self.workers, self.blob_path = workers, blob_path
        env = {**os.environ, 'OPENBLAS_NUM_THREADS': os.environ.get('V0ID_PHP_BLAS_THREADS', '1'), 'OMP_NUM_THREADS': '1'}
        self.proc = subprocess.Popen(command + [script, blob_path, str(workers)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env)

    def _forward(self, ids, pos0, want_logits):
        ids = np.asarray(ids, np.uint32)
        self.proc.stdin.write(struct.pack('<4I', len(ids), pos0, int(want_logits), 0) + ids.tobytes())
        self.proc.stdin.flush()
        if want_logits:
            data = self._read(4 * self.vocab)
            return np.frombuffer(data, np.float32).copy()
        self._read(4)
        return np.empty(0, np.float32)

    def _read(self, n):
        data = b''
        while len(data) < n:
            chunk = self.proc.stdout.read(n - len(data))
            if not chunk:
                raise RuntimeError('the php process stopped; run it by hand: php ' + self.script)
            data += chunk
        return data

    def close(self):
        if self.proc.poll() is None:
            try:
                self.proc.stdin.write(struct.pack('<4I', 0, 0, 0, 1))
                self.proc.stdin.flush()
            except OSError:
                pass
            self.proc.wait(timeout=5)
        if os.path.exists(self.blob_path):
            os.remove(self.blob_path)

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


def blas_library():
    """Name of the CBLAS library the PHP kernels can bind through FFI, or '' (pure-PHP loops)."""
    probe = f"require_once '{os.path.join(PRIMITIVES, 'blas.php')}'; echo v0_blas_init() ? V0Blas::$lib : '';"
    done = subprocess.run([php_command(), '-d', 'ffi.enable=1', '-r', probe], capture_output=True, text=True)
    return done.stdout.strip() if done.returncode == 0 else ''


def build(cfg, state, bundle_path, rebuild=False, threads=None, **_):
    """threads = processes in total (main + workers); default: main + 2 workers with OpenBLAS, main + 4 otherwise."""
    library = blas_library()
    blas = bool(library)
    layout = Layout(cfg, state, dense=True, fuse=blas)
    source = PhpGen(cfg, layout, blas).generate()
    command = [php_command(), '-d', 'ffi.enable=1', '-d', 'opcache.enable_cli=1', '-d', f"opcache.jit={os.environ.get('V0ID_PHP_JIT', 'tracing')}", '-d', 'opcache.jit_buffer_size=128M',
               '-d', 'memory_limit=-1', '-d', 'zend.assertions=-1']
    key = digest(source, read_tree(PRIMITIVES, ('.php',)), layout.data.tobytes()[:0])
    folder = kernel_dir(bundle_path)
    script = os.path.join(folder, f'php_{key}.php')
    with build_lock(script):
        if rebuild or not os.path.exists(script):
            write_atomic(script, source)
    blob_path = private_path(folder, 'weights', '.bin')       # the weights belong to this session, the script to its config
    layout.data.tofile(blob_path)
    # measured on the 33M model: OpenBLAS products are fast enough that more than 2 workers only add traffic; the
    # reference BLAS and the pure-PHP loops have heavier experts and keep gaining up to ~4
    automatic = 2 if 'openblas' in library.lower() else 4
    workers = max(0, (threads or automatic + 1) - 1) if os.environ.get('V0ID_PHP_WORKERS') is None else int(os.environ['V0ID_PHP_WORKERS'])
    workers = min(workers, max(0, (os.cpu_count() or 1) - 1))
    return PhpSession(cfg, layout, script, blob_path, command, workers)
