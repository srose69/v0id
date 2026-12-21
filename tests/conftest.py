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
