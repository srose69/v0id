"""Rust backend (planned): will generate a specialized cdylib per config from primitives/rust."""


def build(*_args, **_kwargs):
    raise NotImplementedError('the rust backend is not implemented yet; use --backend cpp or cuda')
