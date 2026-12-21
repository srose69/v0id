"""Dynamic kernels: generators that turn a model config into specialized source for a backend
(``cpp``, ``zig``, ``cuda``, ``go``, ``java``, ``javame``, ``javashards``, ``wasm``, ``php``, ``rust``), compile it once and load it. Hand-written primitives live in
``primitives/<backend>/``; the generated code only composes them with the config's constants."""
import os

BACKENDS = ('cpp', 'zig', 'cuda', 'go', 'java', 'javame', 'javashards', 'wasm', 'php', 'rust')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def create(backend, cfg, state, bundle_path, **options):
    """-> a Session (see session.py) running this model with the given backend."""
    if backend == 'cpp':
        from . import cpp
        return cpp.build(cfg, state, bundle_path, **options)
    if backend == 'zig':
        from . import zig
        return zig.build(cfg, state, bundle_path, **options)
    if backend == 'go':
        from . import go
        return go.build(cfg, state, bundle_path, **options)
    if backend == 'java':
        from . import java
        return java.build(cfg, state, bundle_path, **options)
    if backend == 'javashards':
        from . import java
        return java.build_sharded(cfg, state, bundle_path, **options)
    if backend == 'javame':
        from . import java
        return java.build_me(cfg, state, bundle_path, **options)
    if backend == 'wasm':
        from . import wasm
        return wasm.build(cfg, state, bundle_path, **options)
    if backend == 'php':
        from . import php
        return php.build(cfg, state, bundle_path, **options)
    if backend == 'cuda':
        from . import cuda
        return cuda.build(cfg, state, bundle_path, **options)
    if backend == 'rust':
        from . import rust
        return rust.build(cfg, state, bundle_path, **options)
    raise ValueError(f'unknown backend {backend!r}; choose from {BACKENDS}')
