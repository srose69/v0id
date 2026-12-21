import torch
from torch.nn import functional as F
import pytest

from models import build_model, config_to_dict
from models.layers import RoutedMoE, SwiMGLU
from .conftest import small_config


def ids(batch=2, length=20, vocab=300, seed=0):
    return torch.randint(7, vocab, (batch, length), generator=torch.Generator().manual_seed(seed))


@pytest.mark.parametrize('residual', [{'type': 'mhc', 'streams': 3}, {'type': 'gate'}, {'type': 'plain'}])
def test_every_residual_type_trains_all_parameters(residual):
    torch.manual_seed(0)
    model = build_model(small_config(residual=residual)).train()
    model(ids(4, 24)).logsumexp(-1).mean().backward()
    missing = [n for n, p in model.named_parameters() if p.grad is None]
    assert not missing
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())


def test_causality_and_local_window(random_model):
    config = config_to_dict(small_config())
    config['layers'] = [{'type': 'block', 'attn': {'heads': 2, 'kv_heads': 1, 'head_dim': 32, 'window': 4},
                         'ffn': {'kind': 'swimglu', 'hidden': 32}}]
    model = random_model(small_config(**{k: v for k, v in config.items() if k != 'name'}))
    base = ids(1, 12)
    for position in (11, 10, 9, 8, 7, 3, 0):
        changed = base.clone()
        changed[0, position] = 9 if base[0, position] != 9 else 10
        delta = (model(changed) - model(base))[0, 11].abs().max().item()
        assert (delta > 0) == (position >= 8), position   # position 11 sees tokens 8..11 only
    future = base.clone()
    future[0, 11] = 5
    assert torch.equal(model(future)[0, :11], model(base)[0, :11])


def test_shared_kv_is_the_same_storage_and_the_consumer_has_no_kv_projections(random_model):
    model = random_model(small_config()).train()
    model(ids())
    source, consumer = model.block1.attn, model.block2.attn
    assert source.last_kv_ptrs == consumer.last_kv_ptrs
    assert not hasattr(consumer, 'k_proj') and not hasattr(consumer, 'v_proj')
    model.zero_grad()
    model.block2.attn.q_proj.weight.requires_grad_(False)
    model(ids()).sum().backward()
    assert source.k_proj.weight.grad.abs().sum() > 0


def test_swimglu_is_the_masked_complement_sum():
    torch.manual_seed(0)
    glu = SwiMGLU(16, 24)
    x = torch.randn(5, 16)
    expected = torch.zeros(5, 24)
    for mask in (glu.mask_logits >= 0).float():
        expected += F.silu(x @ (glu.weight * mask).T) * (x @ (glu.weight * (1 - mask)).T)
    torch.testing.assert_close(glu(x), glu.down_proj(expected))
    assert set(glu.binary_masks().unique().tolist()) <= {0., 1.}
    glu(x).sum().backward()
    assert glu.mask_logits.grad.abs().sum() > 0   # straight-through gradient


def test_router_bias_selects_but_original_affinities_weight():
    torch.manual_seed(0)
    from models.config import FfnConfig
    moe = RoutedMoE(16, FfnConfig(kind='moe', hidden=8, experts=4, top_k=2))
    x = torch.randn(6, 16)
    scores = moe.router(x).sigmoid()
    moe.selection_bias.copy_(torch.tensor([10., 0., 0., -10.]))
    indices, weights = moe.routing(x)
    assert (indices == 0).any(-1).all() and not (indices == 3).any()   # bias moves the selection
    chosen = scores.gather(-1, indices)
    torch.testing.assert_close(weights, chosen / chosen.sum(-1, keepdim=True))  # but not the weights


def test_router_bias_updates_only_after_a_training_step(random_model):
    model = random_model(small_config()).train()
    moe = model.block1.ffn
    before = moe.selection_bias.clone()
    model(ids(4, 16))
    assert moe.assignment_counts.sum() == 4 * 16 * 2 and torch.equal(moe.selection_bias, before)
    model.update_router_bias()
    assert moe.assignment_counts.sum() == 0 and moe.num_updates == 1
    counts = moe.last_counts.float()
    assert torch.equal(moe.selection_bias, before + moe.bias_rate * (counts.mean() - counts).sign())
    model.eval()
    model(ids())
    model.update_router_bias()
    assert moe.num_updates == 1 and moe.assignment_counts.sum() == 0


def test_padding_does_not_leak_into_valid_positions(random_model):
    model = random_model(small_config())
    base = ids(1, 16)
    mask = torch.zeros(1, 16, dtype=torch.bool)
    mask[0, :10] = True
    noisy = base.clone()
    noisy[0, 10:] = ids(1, 6, seed=3)[0]
    torch.testing.assert_close(model(base, mask)[0, :10], model(noisy, mask)[0, :10])


def test_recurrent_loops_share_weights_and_there_is_no_attention():
    one = build_model(small_config())
    config = config_to_dict(small_config())
    config['layers'][2]['loops'] = 5
    five = build_model({k: v for k, v in config.items()})
    assert sum(p.numel() for p in one.parameters()) == sum(p.numel() for p in five.parameters())
    assert not hasattr(one.block3, 'attn')


def test_ple_can_be_disabled_globally_or_per_layer(random_model):
    off = random_model(small_config(ple_dim=None))
    assert off.ple is None and off.block1.ple_read is None and off(ids()).shape == (2, 20, 300)
    config = config_to_dict(small_config())
    config['layers'][1]['ple'] = False
    model = random_model({k: v for k, v in config.items()})
    assert model.block2.ple_read is None and model.block1.ple_read is not None
    assert model.ple.layers == 2 and model(ids()).shape == (2, 20, 300)


def test_head_is_tied_to_the_input_table(random_model):
    model = random_model(small_config())
    assert model.head.decoder.weight is model.embedding.weight


def test_gated_windows_mix_timescales_per_head(random_model):
    """Two windows share q/k/v; a softmax gate per head and token mixes the two attentions."""
    model = random_model(small_config()).eval()
    attn = model.block1.attn
    assert attn.windows == [4, 16] and attn.window_gate is not None
    assert not attn.window_gate.weight.any() and not attn.window_gate.bias.any()   # starts as a uniform mix
    x, tokens = torch.randn(1, 24, 64), ids(1, 24)
    states = {}
    for choice, bias in (('short', [30., -30.]), ('long', [-30., 30.])):
        with torch.no_grad():
            attn.window_gate.bias.copy_(torch.tensor(bias).repeat(attn.n_heads))
        states[choice] = attn(x)[0]
    # a saturated gate reproduces the single-window layer with the same weights
    for choice, window in (('short', 4), ('long', 16)):
        single = config_to_dict(small_config())
        single['layers'][0]['attn']['window'] = window
        reference = build_model(single).eval().block1.attn
        reference.load_state_dict({k: v for k, v in attn.state_dict().items() if 'window_gate' not in k})
        torch.testing.assert_close(states[choice], reference(x)[0], atol=1e-5, rtol=1e-5)
    assert (states['short'] - states['long']).abs().max() > 1e-3
    torch.nn.init.zeros_(attn.window_gate.bias)
    assert model(tokens).shape == (1, 24, 300)
