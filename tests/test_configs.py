"""Every shipped config loads, builds, runs, and (the smaller ones) the generated runtimes reproduce it."""
import glob
from pathlib import Path

import numpy as np
import pytest
import torch

from models import build_model, config_to_dict, load_config
from training import data as D
from .conftest import CUDA, ROOT
from .test_runtime import BACKENDS, make_bundle

CONFIGS = sorted(glob.glob(str(ROOT / 'models' / 'configs' / '*.yaml')))
SMALL = ('v0id-nano', 'v0id-chat-14m', 'v0id-kv-split-3', 'v0id-sparse-attn', 'v0id-loop-deep', 'v0id-q4', 'v0id-long-8k', 'v0id-10m')


def name(path):
    return Path(path).stem


@pytest.mark.parametrize('path', CONFIGS, ids=name)
def test_config_loads_builds_and_runs(path):
    cfg = load_config(path)
    assert cfg.name == name(path)
    model = build_model(cfg).eval()
    ids = torch.randint(7, cfg.vocab_size, (1, 24))
    with torch.no_grad():
        assert torch.isfinite(model(ids)).all()


@pytest.fixture(scope='module')
def tok():
    return D.train_tokenizer(['hello there my friend', 'hi how are you today', 'fine thanks and you'] * 6, 300)


@pytest.mark.parametrize('backend', BACKENDS)
@pytest.mark.parametrize('config', SMALL)
def test_runtime_reproduces_the_shipped_config(tmp_path, tok, config, backend):
    if backend != 'cpp' and config not in ('v0id-kv-split-3', 'v0id-sparse-attn', 'v0id-loop-deep'):
        pytest.skip('one cpp build per config, the other backends on the schedule/loop configs')
    data = config_to_dict(load_config(ROOT / 'models' / 'configs' / f'{config}.yaml', vocab_size=tok.get_vocab_size()))
    model, session, _ = make_bundle(tmp_path, tok, data, backend=backend if isinstance(backend, str) else backend.values[0])
    ids = torch.randint(7, tok.get_vocab_size(), (1, 41), generator=torch.Generator().manual_seed(2))
    with torch.no_grad():
        expected = model(ids)[0].numpy()
    np.testing.assert_allclose(session.run(ids[0].tolist()), expected[-1], atol=5e-5)
    session.reset()
    for i in range(41):
        np.testing.assert_allclose(session.run([int(ids[0, i])]), expected[i], atol=5e-5)
