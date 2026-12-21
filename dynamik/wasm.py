"""WebAssembly backend: the Zig kernels compiled for wasm32 with SIMD128, single-threaded, no libc. The module
exports v0id_alloc / v0id_free (buffers in its linear memory: the weights, the ids, the logits), v0id_create,
v0id_forward and v0id_destroy; web/v0id.js wraps them. The weights are the same blob the native backends use.
"""
import os
import shutil
import subprocess

from .build import build_lock, digest, kernel_dir, read_tree
from .layout import Layout
from .zig import PRIMITIVES, ZigGen, zig_command

EXTRA = '''
export fn v0id_alloc(n: usize) ?[*]u8 {
    const m = v.gpa.alignedAlloc(u8, .@"64", n) catch return null;
    return m.ptr;
}
export fn v0id_free(p: [*]u8, n: usize) void {
    v.gpa.free(p[0..n]);
}
'''
MT_FLAGS = ['-target', 'wasm32-freestanding', '-fno-entry', '-rdynamic', '-O', 'ReleaseFast', '-mcpu=generic+simd128+atomics+bulk_memory', '-fno-single-threaded',
            '--import-memory', '--shared-memory', '--max-memory=2147483648', '--export=__stack_pointer', '--name', 'v0id-mt']
FLAGS = ['-target', 'wasm32-freestanding', '-fno-entry', '-rdynamic', '-O', 'ReleaseFast', '-mcpu=generic+simd128', '-fsingle-threaded',
         '--name', 'v0id']


class MtGen(ZigGen):
    mt = True


def compile_wasm(cfg, layout, rebuild=False, bundle_path='.', threads=False):
    """Path of the compiled module for this config (cached by source and compiler). threads=True builds the variant for
    Web Workers: shared imported memory, atomics, begin/finish calls."""
    flags = MT_FLAGS if threads else FLAGS
    source = (MtGen if threads else ZigGen)(cfg, layout).generate() + EXTRA
    zig = zig_command()
    version = subprocess.run([*zig, 'version'], capture_output=True, text=True).stdout.strip()
    key = digest(source, read_tree(PRIMITIVES, ('.zig',)), version, ' '.join(flags))
    folder = os.path.join(kernel_dir(bundle_path), f'wasm_{key}')
    out = os.path.join(folder, 'v0id-mt.wasm' if threads else 'v0id.wasm')
    with build_lock(folder):
        if rebuild or not os.path.exists(out):
            os.makedirs(folder, exist_ok=True)
            for name in os.listdir(PRIMITIVES):
                if name.endswith('.zig'):
                    shutil.copy(os.path.join(PRIMITIVES, name), os.path.join(folder, name))
            with open(os.path.join(folder, 'main.zig'), 'w', encoding='utf-8') as stream:
                stream.write(source)
            done = subprocess.run([*zig, 'build-exe', *flags, 'main.zig'], cwd=folder, capture_output=True, text=True)
            if done.returncode:
                raise RuntimeError(f'zig build (wasm) failed:\n{done.stderr[-5000:]}')
    return out


class WasmModel:
    """What the wasm backend builds: the module and the weights it expects. Nothing runs in Python; web/v0id.js (or
    web/cli.mjs under Node) loads them."""
    def __init__(self, cfg, layout, wasm, wasm_mt=None):
        self.cfg, self.layout, self.wasm, self.wasm_mt = cfg, layout, wasm, wasm_mt


def build(cfg, state, bundle_path, rebuild=False, **_):
    layout = Layout(cfg, state)
    return WasmModel(cfg, layout, compile_wasm(cfg, layout, rebuild, bundle_path), compile_wasm(cfg, layout, rebuild, bundle_path, threads=True))
