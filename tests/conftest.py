import os
from pathlib import Path
import sys

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
# Generated runtime kernels are keyed by a hash of config + source; keep them between runs.
os.environ.setdefault('V0ID_KERNEL_DIR', str(ROOT / 'tests' / '.kernels'))

from models import build_model, load_config  # noqa: E402
from training import data as D  # noqa: E402


def pytest_addoption(parser):
    parser.addoption('--changed', nargs='?', const='HEAD', default=None, metavar='REF',
                     help='run only the tests the files changed since REF (default HEAD; untracked files included) need, see tests/changed.py')
    parser.addoption('--midlet', action='store_true',
                     help='run only the MIDlet tests (they build a Java ME MIDlet with ProGuard, which downloads tools from Maven Central, and run it in MicroEmulator '
                          'on virtual displays), one process: slow, and they fight over ports and displays on parallel workers, so the default run leaves them out')


def pytest_configure(config):
    if config.getoption('--midlet'):                  # before xdist reads its options
        config.option.numprocesses = 0
        config.option.dist = 'no'


def _split_midlet_tests(config, items):
    """The default run drops the MIDlet tests, `--midlet` keeps nothing else."""
    wanted = config.getoption('--midlet')
    out = [item for item in items if (item.get_closest_marker('midlet') is not None) != wanted]
    if out:
        config.hook.pytest_deselected(items=out)
        items[:] = [item for item in items if item not in out]
    if out and not wanted:
        config.pluginmanager.get_plugin('terminalreporter').write_line(f'{len(out)} MIDlet tests left out of the default run: pytest --midlet (one process, needs xvfb for the emulators)')


def pytest_collection_modifyitems(config, items):
    _split_midlet_tests(config, items)
    ref = config.getoption('--changed')
    if ref is None:
        return
    from tests import changed
    paths = changed.changed_paths(ref)
    ids = [item.nodeid for item in items]
    keep = set(changed.select(paths, ids))
    config.pluginmanager.get_plugin('terminalreporter').write_line(f'--changed {ref}: ' + (f'{len(paths)} files, {len(keep)} of {len(items)} tests' if paths else 'no changes, nothing to run'))
    for line in changed.explain(paths)[:12]:
        config.pluginmanager.get_plugin('terminalreporter').write_line(line)
    deselected = [item for item in items if item.nodeid not in keep]
    config.hook.pytest_deselected(items=deselected)
    items[:] = [item for item in items if item.nodeid in keep]


def small_config(**overrides):
    """models/configs/v0id-test.yaml with top-level overrides."""
    return load_config(ROOT / 'models/configs/v0id-test.yaml', **overrides)


@pytest.fixture
def tokenizer():
    texts = ['hello there my friend', 'hi how are you today', 'fine thanks and you', 'привет, как дела'] * 4
    return D.train_tokenizer(texts, 300)


@pytest.fixture
def random_model():
    """Factory: model with random router biases so routing is non-trivial."""
    def make(config):
        torch.manual_seed(7)
        model = build_model(config)
        for moe in model.moe_layers():
            moe.selection_bias.copy_(torch.randn_like(moe.selection_bias) * .3)
        return model.eval()
    return make


CUDA = torch.cuda.is_available()
