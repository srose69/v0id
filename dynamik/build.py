"""Shared build helpers: where generated sources and compiled kernels live, hashing, running a compiler."""
import contextlib
import fcntl
import hashlib
import itertools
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


@contextlib.contextmanager
def build_lock(target):
    """Exclusive lock on <target>.lock: the tests (and any two programs) may ask for the same kernels at the same time; one
    builds, the others wait and find the result. Check for the product again after taking the lock."""
    os.makedirs(os.path.dirname(os.path.abspath(target)), exist_ok=True)
    with open(target + '.lock', 'w') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


_counter = itertools.count()


def private_path(directory, stem, suffix):
    """A file name no other process or session uses: for data that belongs to one running session (the weights a
    server process reads at startup)."""
    return os.path.join(directory, f'{stem}.{os.getpid()}.{next(_counter)}{suffix}')


def write_atomic(path, text):
    tmp = private_path(os.path.dirname(path), os.path.basename(path), '.tmp')
    with open(tmp, 'w', encoding='utf-8') as stream:
        stream.write(text)
    os.replace(tmp, path)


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
    with build_lock(out):
        if rebuild or not os.path.exists(out):
            write_atomic(src, source)
            tmp = private_path(directory, name, '.so.tmp')
            done = subprocess.run(command(src, tmp), capture_output=True, text=True)
            if done.returncode:
                raise RuntimeError(f'kernel build failed ({" ".join(command(src, out)[:2])}):\n{done.stderr[-4000:]}')
            os.replace(tmp, out)
    return out
