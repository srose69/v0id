"""Shared build helpers: where generated sources and compiled kernels live, hashing, running a compiler."""
import hashlib
import os
import subprocess


def kernel_dir(bundle_path):
    """.v0id_kernels/ next to the bundle (shared by bundles with the same generated kernels),
    $V0ID_KERNEL_DIR, or ~/.cache/v0id/kernels when the folder is read-only."""
    beside = os.path.join(os.path.dirname(os.path.abspath(bundle_path)), '.v0id_kernels')
    for candidate in (os.environ.get('V0ID_KERNEL_DIR'), beside, os.path.join(os.path.expanduser('~'), '.cache', 'v0id', 'kernels')):
        if not candidate:
            continue
        try:
            os.makedirs(candidate, exist_ok=True)
            probe = os.path.join(candidate, '.write-test')
            open(probe, 'w').close()
            os.remove(probe)
            return candidate
        except OSError:
            continue
    raise OSError('no writable directory for generated kernels; set V0ID_KERNEL_DIR')


def read_tree(directory, suffixes):
    """Concatenated text of the primitive sources (part of the cache key)."""
    text = []
    for name in sorted(os.listdir(directory)):
        if name.endswith(suffixes):
            text.append(open(os.path.join(directory, name), encoding='utf-8').read())
    return '\n'.join(text)


def digest(*parts):
    h = hashlib.sha1()
    for p in parts:
        h.update(p.encode() if isinstance(p, str) else p)
    return h.hexdigest()[:14]


def compile_cached(directory, name, source, extension, command, rebuild=False, extra_files=()):
    """Write `source` as <name>.<extension>, run `command(src, out)` to produce <name>.so; skip if it exists."""
    src = os.path.join(directory, f'{name}.{extension}')
    out = os.path.join(directory, f'{name}.so')
    if rebuild or not os.path.exists(out):
        with open(src, 'w', encoding='utf-8') as stream:
            stream.write(source)
        done = subprocess.run(command(src, out + '.tmp'), capture_output=True, text=True)
        if done.returncode:
            raise RuntimeError(f'kernel build failed ({" ".join(command(src, out)[:2])}):\n{done.stderr[-4000:]}')
        os.replace(out + '.tmp', out)
    return out
